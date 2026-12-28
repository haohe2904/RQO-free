function runs = run_qofree_almssn(problem, x0, options, A, eqindices, ineqindices)
% ALM-SSN for the QO-free models, adapted from Zhou et al. (2023),
% Algorithms 3.1 and 4.1 and the almssn-master numerical implementation.
% The fixed-rank case adds a classical quadratic term for sampled equalities.
% Stable identification uses general nonlinear inequality derivatives.
% Returns results for both line searches by default, in order LS-I and LS-II.

M = problem.M;
fixedRank = nargin == 6;
stable = nargin == 3 && isfield(problem,'almssnTieActive');
if stable
    runs = run_stable_almssn(problem, x0, options);
    return;
end
if fixedRank
    eqindices = eqindices(:);
    ineqindices = ineqindices(:);
    target = reshape(A(eqindices), [], 1);
    toMatrix = @(X) X.U * X.S * X.V';
    toAmbient = @(X,D) toMatrix(M.tangent2ambient(X,D));
else
    eqindices = zeros(0,1);
    ineqindices = (1:numel(x0))';
    target = zeros(0,1);
    toMatrix = @(X) X;
    toAmbient = @(X,D) D;
end
numInequalities = numel(ineqindices);
numEqualities = numel(eqindices);

opts = struct('maxOuterIter',5000,'maxtime',300,'tolKKTres',1e-8, ...
    'verbosity',3,'maxFirstOrderIter',300,'maxNewtonIter',10,'maxCGIter',300, ...
    'sigma0',1,'tau',0.99,'sigmaFactor',1.25,'gradnormDecay',0.95,'newtonStart',5e-4, ...
    'variants',1:2);
common = {'maxOuterIter','maxtime','tolKKTres','verbosity'};
for i = 1:numel(common)
    key = common{i};
    if isfield(options,key), opts.(key) = options.(key); end
end
if isfield(options,'almssn'), opts = mergeOptions(opts,options.almssn); end

names = {'ALMSSN-LS-I','ALMSSN-LS-II'};
for k = 1:numel(opts.variants)
    variant = opts.variants(k);
    if opts.verbosity > 0, fprintf('Starting %s\n',names{variant}); end
    runs(k) = solve(variant,names{variant}); %#ok<AGROW>
end

    function result = solve(variant,name)
        clock = tic;
        x = x0;
        lambda = zeros(numInequalities,1);
        nu = zeros(numEqualities,1);
        sigma = opts.sigma0;
        prevFeas = Inf;
        subiter = 0;
        newtonStarted = false;
        stream = [];
        reason = 'Maximum outer iterations reached';
        matrix = toMatrix(x);
        residual = kkt(x,matrix,lambda,nu);
        if isfield(options,'rubRecord'), options.rubRecord(residual); end
        info = record(0,0,0,0,sigma);
        lastPrinted = -1;
        printedDecade = Inf;
        stalled = 0;
        for iter = 1:opts.maxOuterIter
            if ~isfinite(residual)
                reason = 'Nonfinite KKT residual';
                break;
            elseif residual <= opts.tolKKTres
                reason = 'KKT residual tolerance reached';
                break;
            elseif toc(clock) >= opts.maxtime
                reason = 'Maximum time reached';
                break;
            end

            innerTol = max(0.1*opts.tolKKTres, ...
                min(opts.gradnormDecay^iter,5*prevFeas));
            shiftLambda = lambda;
            shiftNu = nu;
            subproblem.M = M;
            subproblem.cost = @(Y) augCost(Y,sigma,shiftLambda,shiftNu);
            subproblem.egrad = @(Y) augGrad(Y,sigma,shiftLambda,shiftNu);
            grad = M.egrad2rgrad(x,subproblem.egrad(x));
            gradNorm = M.norm(x,grad);
            warmTol = max(innerTol,opts.newtonStart);
            warmSteps = 0;
            if gradNorm > warmTol && opts.maxFirstOrderIter > 0
                warmOpts = struct('verbosity',0,'tolgradnorm',warmTol, ...
                    'maxiter',opts.maxFirstOrderIter,'minstepsize',eps, ...
                    'maxtime',max(0,opts.maxtime-toc(clock)));
                [x,~,warmInfo] = rlbfgs(subproblem,x,warmOpts);
                warmSteps = warmInfo(end).iter;
                grad = M.egrad2rgrad(x,subproblem.egrad(x));
                gradNorm = M.norm(x,grad);
            end

            numNewton = 0;
            numCG = 0;
            numLimits = 0;
            if gradNorm <= opts.newtonStart || newtonStarted
                for inner = 1:opts.maxNewtonIter
                    if ~isfinite(gradNorm) || gradNorm <= innerTol || toc(clock) >= opts.maxtime
                        break;
                    end
                    newtonStarted = true;
                    [G,shifted] = augGrad(x,sigma,shiftLambda,shiftNu);
                    active = shifted > 0;
                    ties = shifted == 0;
                    if any(ties)
                        if isempty(stream)
                            stream = RandStream('mt19937ar','Seed',0);
                        end
                        active(ties) = selectTies(x,ineqindices(ties),stream);
                    end

                    % Fix one B-derivative throughout the linear solve.
                    H = @(D) hessAction(x,D,G,sigma,active);
                    reg = gradNorm;
                    cgTol = min(1e-5,gradNorm^2);
                    for retry = 1:3
                        [dir,solved,cgSteps,negative] = solveCG(M,x,H,grad,reg,cgTol, ...
                            opts.maxCGIter,clock,opts.maxtime);
                        numCG = numCG + cgSteps;
                        if solved || negative >= 0 || toc(clock) >= opts.maxtime
                            break;
                        end
                        reg = max(2*reg,reg-2*negative);
                    end
                    if ~solved
                        dir = M.lincomb(x,-1,grad);
                    end
                    slope = M.inner(x,grad,dir);
                    dirNorm = M.norm(x,dir);
                    if variant == 1 && -slope < min(1,1e-3*dirNorm^0.05)*dirNorm^2
                        dir = M.lincomb(x,-1,grad);
                        slope = -gradNorm^2;
                    end

                    [trial,accepted,limit] = backtrack(subproblem,x,dir,gradNorm, ...
                        slope,variant,clock,opts.maxtime);
                    numLimits = numLimits + limit;
                    if ~accepted, break; end
                    x = trial;
                    numNewton = numNewton + 1;
                    grad = M.egrad2rgrad(x,subproblem.egrad(x));
                    gradNorm = M.norm(x,grad);
                end
            end
            % One initial check if neither phase took a step. Keep newton_iter exact.
            subiter = subiter + max(1, warmSteps + numNewton);

            oldMatrix = matrix;
            oldResidual = residual;
            matrix = toMatrix(x);
            [g,h] = constraints(x,matrix);
            shifted = g + lambda/sigma;
            feas = max(norm(g-min(shifted,0)),norm(h));
            lambda = max(lambda+sigma*g,0);
            nu = nu + sigma*h;
            residual = kkt(x,matrix,lambda,nu);
            if isfield(options,'rubRecord'), options.rubRecord(residual); end
            info(end+1) = record(iter,numNewton,numCG,numLimits,sigma); %#ok<AGROW>
            printStats(info(end),false);

            if residual <= opts.tolKKTres
                reason = 'KKT residual tolerance reached';
                break;
            elseif ~isfinite(residual)
                reason = 'Nonfinite KKT residual';
                break;
            elseif toc(clock) >= opts.maxtime
                reason = 'Maximum time reached';
                break;
            end
            if abs(residual-oldResidual) <= 10*eps(max(1,residual)) && ...
                    norm(matrix-oldMatrix,'fro') <= 10*eps(max(1,norm(matrix,'fro')))
                stalled = stalled + 1;
                if stalled >= 5
                    reason = 'Numerical stagnation';
                    break;
                end
            else
                stalled = 0;
            end

            if feas > opts.tau*prevFeas && feas > opts.tolKKTres
                sigma = max([opts.sigmaFactor*sigma,norm(lambda)^1.02,norm(nu)^1.02]);
            end
            prevFeas = feas;
        end

        if isfinite(residual) && residual <= opts.tolKKTres
            reason = 'KKT residual tolerance reached';
        end
        info(end).stop_reason = reason;
        printStats(info(end),true);
        if opts.verbosity > 0
            fprintf('%s stop: %s (iter %d, subiter %d, KKT residual %.4e)\n', ...
                name,reason,info(end).iter,subiter,residual);
        end
        result = struct('x',x,'cost',info(end).cost,'residual',residual,'info',info, ...
            'success',isfinite(residual) && residual <= opts.tolKKTres,'time',info(end).time, ...
            'lambda',lambda,'nu',nu);

        function stats = record(iter,nNewton,nCG,nLimits,penalty)
            stats = struct('iter',iter,'subiter',subiter,'cost',problem.cost(x), ...
                'KKT_residual',residual,'time',toc(clock),'newton_iter',nNewton, ...
                'cg_iter',nCG,'linesearch_limits',nLimits,'sigma',penalty);
        end

        function printStats(stats,final)
            if stats.iter == 0, return; end
            decade = floor(log10(stats.KKT_residual));
            show = opts.verbosity == 2 || (opts.verbosity >= 3 && ...
                (stats.iter == 1 || decade < printedDecade)) || ...
                (opts.verbosity == 1 && (stats.iter == 1 || mod(stats.iter,100) == 0));
            if opts.verbosity > 0 && stats.iter ~= lastPrinted && (show || final)
                fprintf('Iter: %d, Subiter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
                    stats.iter,stats.subiter,stats.cost,stats.KKT_residual,stats.time);
                printedDecade = decade;
                lastPrinted = stats.iter;
            end
        end
    end

    function [g,h] = constraints(~,matrix)
        g = -reshape(matrix(ineqindices),[],1);
        h = reshape(matrix(eqindices),[],1)-target;
    end

    function cost = augCost(Y,sigma,lambda,nu)
        [g,h] = constraints(Y,toMatrix(Y));
        cost = problem.cost(Y) + sigma/2*(norm(max(g+lambda/sigma,0))^2+norm(h+nu/sigma)^2);
    end

    function [G,shifted] = augGrad(Y,sigma,lambda,nu)
        [g,h] = constraints(Y,toMatrix(Y));
        shifted = g+lambda/sigma;
        G = lagGradient(Y,sigma*max(shifted,0),nu+sigma*h);
    end

    function G = lagGradient(Y,lambda,nu)
        G = problem.egrad(Y);
        G(eqindices) = reshape(G(eqindices),[],1) + nu;
        G(ineqindices) = reshape(G(ineqindices),[],1) - lambda;
    end

    function HD = hessAction(Y,D,G,sigma,active)
        ambient = toAmbient(Y,D);
        B = problem.ehess(Y,D);
        B(eqindices) = B(eqindices) + sigma*ambient(eqindices);
        B(ineqindices) = reshape(B(ineqindices),[],1) + sigma*active.*reshape(ambient(ineqindices),[],1);
        HD = M.ehess2rhess(Y,G,B,D);
    end

    function active = selectTies(Y,indices,stream)
        if fixedRank
            L = Y.U*Y.S;
            R = Y.V;
            dL = randn(stream,size(L));
            dR = randn(stream,size(R));
            [rows,cols] = ind2sub(size(A),indices);
            % A single rank-preserving curve determines a simultaneous sign
            % pattern. The quadratic term breaks ties with zero derivative.
            first = sum(dL(rows,:).*R(cols,:) + L(rows,:).*dR(cols,:),2);
            second = sum(dL(rows,:).*dR(cols,:),2);
            active = first < 0 | (first == 0 & second < 0);
        else
            D = M.proj(Y,randn(stream,size(Y)));
            % At a tied +1 entry, a nonconstant sphere curve moves inward.
            active = D(indices) < 0 | (D(indices) == 0 & Y(indices) == 1);
        end
    end

    function value = kkt(Y,matrix,lambda,nu)
        [g,h] = constraints(Y,matrix);
        grad = M.egrad2rgrad(Y,lagGradient(Y,lambda,nu));
        value = qofree_kkt_value(M.norm(Y,grad),g,lambda,h, ...
            qofree_manifold_violation(Y,M.name()));
    end
end

function [dir,ok,iter,negative] = solveCG(M,x,H,grad,reg,tol,maxiter,clock,maxtime)
% Truncated CG in the tangent metric, with a curvature report for the restart.
dir = M.zerovec(x);
r = M.lincomb(x,-1,grad);
p = r;
rsq = M.inner(x,r,r);
iter = 0;
negative = 0;
ok = false;
for k = 1:maxiter
    if toc(clock) >= maxtime, return; end
    iter = k;
    Hp = M.lincomb(x,1,H(p),reg,p);
    curvature = M.inner(x,p,Hp);
    if ~isfinite(curvature), return; end
    if curvature <= 0
        negative = curvature/M.inner(x,p,p);
        return;
    end
    step = rsq/curvature;
    dir = M.lincomb(x,1,dir,step,p);
    r = M.lincomb(x,1,r,-step,Hp);
    updated = M.inner(x,r,r);
    if ~isfinite(updated), return; end
    if sqrt(updated) <= tol
        ok = true;
        return;
    end
    p = M.lincomb(x,1,r,updated/rsq,p);
    rsq = updated;
end
end

function [trial,accepted,limit] = backtrack(problem,x,dir,gNorm,slope,variant,clock,maxtime)
% LS-I uses Armijo on the augmented objective. LS-II follows the paper's
% gradient-norm rule, using the final finite trial if it reaches the cap.
M = problem.M;
trial = x;
accepted = false;
limit = false;
mu = 0.1;
if variant == 1
    baseCost = problem.cost(x);
    roundoff = 8*eps(max(1,abs(baseCost)));
end
for count = 0:14
    if toc(clock) >= maxtime, return; end
    step = 0.5^count;
    trial = M.retr(x,dir,step);
    if isfield(problem,'valid') && ~problem.valid(trial)
        measure = Inf;
        continue;
    end
    if variant == 1
        measure = problem.cost(trial);
        bound = baseCost + mu*step*slope;
        % Close to stationarity the predicted Armijo decrease may round
        % away. Accept a numerically indistinguishable cost only if the
        % gradient confirms meaningful progress.
        if measure > bound && abs(measure-baseCost) <= roundoff && ...
                abs(mu*step*slope) <= roundoff
            trialGrad = M.egrad2rgrad(trial,problem.egrad(trial));
            if M.norm(trial,trialGrad) <= (1-2*mu*step)*gNorm
                accepted = true;
                return;
            end
        end
    else
        trialGrad = M.egrad2rgrad(trial,problem.egrad(trial));
        measure = M.norm(trial,trialGrad);
        bound = (1-2*mu*step)*gNorm;
    end
    if isfinite(measure) && measure <= bound
        accepted = true;
        return;
    end
end
limit = true;
accepted = variant == 2 && isfinite(measure);
end
