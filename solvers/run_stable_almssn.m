function runs = run_stable_almssn(problem, x0, options)
% Zhou et al. (2023), Algorithms 3.1 and 4.1, for c(x) = -problem.g(x) <= 0.
% The benchmark provides a strictly feasible x0, also used as x_feas.
M = problem.M;
opts = struct('maxOuterIter',5000,'maxtime',300,'tolKKTres',1e-8,'verbosity',3, ...
    'maxInnerIter',5000,'maxCGIter',1000,'sigma0',1,'tau',0.25, ...
    'sigmaFactor',10,'alpha',0.02,'gradnormDecay',0.1,'variants',1:2, ...
    'forcingExponent',1,'shiftScale',200,'shiftDecay',0.7,'shiftExponent',1, ...
    'lineSearchMu',0.1,'backtrackFactor',0.5,'maxBacktrack',14);
for key = {'maxOuterIter','maxtime','tolKKTres','verbosity'}
    if isfield(options,key{1}), opts.(key{1}) = options.(key{1}); end
end
if isfield(options,'almssn'), opts = mergeOptions(opts,options.almssn); end
if ~problem.valid(x0) || any(problem.g(x0) < 0)
    error('StableALMSSN:InitialPoint','The benchmark must provide a feasible reference point.');
end
names = {'ALMSSN-LS-I','ALMSSN-LS-II'};
optionFields = {'ls1','ls2'};
for k = 1:numel(opts.variants)
    variant = opts.variants(k);
    name = names{variant};
    if opts.verbosity > 0, fprintf('Starting %s\n',name); end
    runOpts = opts;
    field = optionFields{variant};
    if isfield(opts,field), runOpts = mergeOptions(opts,opts.(field)); end
    runs(k) = solve(variant,name,runOpts); %#ok<AGROW>
end

    function result = solve(variant,name,opts)
        clock = tic;
        x = x0;
        lambda = zeros(size(problem.g(x0)));
        sigma = opts.sigma0;
        phi = problem.cost(x0); % (3.9), since lambda = 0 and x0 is feasible.
        prevGap = 0;
        residual = kkt(x,lambda);
        if isfield(options,'rubRecord'), options.rubRecord(residual); end
        subiter = 0;
        lastPrinted = -1;
        printedDecade = Inf;
        lastInnerPrint = 0;
        reason = 'Maximum outer iterations reached';
        info = record(0,0,0,0,sigma);

        for iter = 1:opts.maxOuterIter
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

            % Section 5.3 constrained experiment: epsilon_k = 0.1^k.
            innerTol = max(realmin,opts.gradnormDecay^iter);
            p = x;
            if augCost(p,sigma,lambda) > phi
                p = x0; % Remark 4.4.
            end
            [p,inner,steps,limits,innerReason] = subproblem(p,sigma,lambda,innerTol,iter);
            % Include an immediate inner stop without changing the Newton step count.
            subiter = subiter + max(1, inner);
            if ~isempty(innerReason)
                reason = innerReason;
                break;
            end
            % Steps (ii)-(iv) follow a point satisfying both tests in (3.10).
            x = p;
            c = -problem.g(x);
            z = min(c+lambda/sigma,0);
            gap = norm(c-z);
            lambda = max(lambda+sigma*c,0);
            residual = kkt(x,lambda);
            if isfield(options,'rubRecord'), options.rubRecord(residual); end
            info(end+1) = record(iter,inner,steps,limits,sigma); %#ok<AGROW>
            printStats(info(end),false);
            if gap > opts.tau*prevGap
                sigma = max(opts.sigmaFactor*sigma,norm(lambda)^(1+opts.alpha));
            end
            prevGap = gap;
        end

        if residual <= opts.tolKKTres, reason = 'KKT residual tolerance reached'; end
        info(end).subiter = subiter;
        info(end).time = toc(clock);
        info(end).stop_reason = reason;
        printStats(info(end),true);
        if opts.verbosity > 0
            fprintf('%s stop: %s (iter %d, subiter %d, KKT residual %.4e)\n', ...
                name,reason,info(end).iter,subiter,residual);
        end
        result = struct('x',x,'cost',info(end).cost,'residual',residual,'info',info, ...
            'success',isfinite(residual) && residual <= opts.tolKKTres,'time',toc(clock), ...
            'lambda',lambda,'nu',zeros(0,1));

        function [p,inner,totalCG,limits,innerReason] = subproblem(p,sigma,lambda,tol,outer)
            inner = 0;
            totalCG = 0;
            limits = 0;
            innerReason = '';
            step = NaN;
            [grad,shifted] = augGradient(p,sigma,lambda);
            gradNorm = M.norm(p,grad);
            while isfinite(gradNorm) && gradNorm >= tol && inner < opts.maxInnerIter
                if toc(clock) >= opts.maxtime, break; end
                % Use the forcing bound in (4.6).
                selected = shifted > 0;
                atKink = shifted == 0;
                if any(atKink)
                    pattern = problem.almssnTieActive(p);
                    selected(atKink) = pattern(atKink);
                end
                [H,J] = problem.qoMatrices(p,sigma*max(shifted,0));
                J = J(:,selected);
                H = (H+H')/2 + sigma*(J*J');
                [encode,decode] = problem.coordinates(p);
                forcing = min(1e-5/(inner+1),gradNorm^(1+opts.forcingExponent));
                % Section 5.1: restart CG with the negative-curvature shift.
                shift = min(opts.shiftDecay^inner,opts.shiftScale*gradNorm^opts.shiftExponent);
                coordinates = encode(grad);
                while true
                    [d,ok,steps,curvature] = tangentCG(H,shift,coordinates, ...
                        forcing,opts.maxCGIter,clock,opts.maxtime);
                    totalCG = totalCG+steps;
                    if curvature >= 0 || toc(clock) >= opts.maxtime, break; end
                    shift = -2*curvature;
                end
                if ok
                    direction = decode(d);
                else
                    direction = M.lincomb(p,-1,grad);
                end
                slope = M.inner(p,grad,direction);
                if variant == 1
                    dirNorm = M.norm(p,direction);
                    if -slope < min(1,1e-3*dirNorm^0.05)*dirNorm^2
                        direction = M.lincomb(p,-1,grad);
                        slope = -gradNorm^2;
                    end
                end

                [trial,accepted,limit,trialStep] = lineSearch(p,direction,gradNorm,slope, ...
                    sigma,lambda,variant,clock,opts);
                limits = limits+limit;
                if isfinite(trialStep), step = trialStep; end
                if ~accepted
                    if toc(clock) >= opts.maxtime, break; end
                    innerReason = 'Augmented subproblem line search failed';
                    printInner(outer,inner,gradNorm,tol,step,limits,true);
                    return;
                end
                p = trial;
                inner = inner+1;
                [grad,shifted] = augGradient(p,sigma,lambda);
                gradNorm = M.norm(p,grad);
                printInner(outer,inner,gradNorm,tol,step,limits,false);
            end
            if gradNorm < tol && augCost(p,sigma,lambda) <= phi
                return;
            elseif toc(clock) >= opts.maxtime
                innerReason = 'Maximum time reached in augmented subproblem';
            elseif inner >= opts.maxInnerIter
                innerReason = 'Maximum inner iterations reached in augmented subproblem';
            else
                innerReason = 'Augmented subproblem did not meet (3.10)';
            end
            printInner(outer,inner,gradNorm,tol,step,limits,true);
        end

        function printInner(outer,inner,gradNorm,tol,step,limits,final)
            if opts.verbosity < 2, return; end
            elapsed = toc(clock);
            if elapsed-lastInnerPrint >= 5 || final
                fprintf(['  %s inner: outer %d, Subiter: %d, grad: %.3e, target: %.3e, ' ...
                    'step: %.3e, backtrack limits: %d, Time: %.2f\n'], ...
                    name,outer,subiter+max(1, inner),gradNorm,tol,step,limits,elapsed);
                lastInnerPrint = elapsed;
            end
        end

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

    function [trial,accepted,limit,step] = lineSearch(p,d,gradNorm,slope,sigma,lambda,variant,clock,opts)
        % LS-I uses (4.8) without a backtrack cap. LS-II uses m_max.
        mu = opts.lineSearchMu;
        maxBacktrack = opts.maxBacktrack;
        accepted = false;
        limit = false;
        trial = p;
        step = NaN;
        m = 0;
        while toc(clock) < opts.maxtime
            step = opts.backtrackFactor^m;
            trial = M.retr(p,d,step);
            if isequal(trial,p), return; end % Retraction cannot represent this step.
            valid = problem.valid(trial);
            measure = Inf;
            if valid
                if variant == 1
                    change = augCostChange(p,trial,sigma,lambda);
                    accepted = isfinite(change) && change <= mu*step*slope;
                else
                    trialGrad = augGradient(trial,sigma,lambda);
                    measure = M.norm(trial,trialGrad);
                    accepted = isfinite(measure) && measure <= (1-2*mu*step)*gradNorm;
                end
            end
            if accepted, return; end
            if variant == 2 && m == maxBacktrack
                limit = true;
                accepted = valid && isfinite(measure);
                return;
            end
            m = m+1;
        end
    end

    function delta = augCostChange(p,trial,sigma,lambda)
        if isfield(problem,'valueDifferences')
            [df,dg] = problem.valueDifferences(p,trial);
            shifted = lambda/sigma-problem.g(p);
            positive = max(shifted,0);
            change = max(shifted-dg,0);
            active = shifted > 0;
            change(active) = max(-dg(active),-shifted(active));
            delta = df + (sigma/2)*(change'*(2*positive+change));
        else
            delta = augCost(trial,sigma,lambda)-augCost(p,sigma,lambda);
        end
    end

    function value = augCost(p,sigma,lambda)
        positive = max(lambda/sigma-problem.g(p),0);
        value = problem.cost(p) + (sigma/2)*(positive'*positive);
    end

    function [grad,shifted] = augGradient(p,sigma,lambda)
        shifted = lambda/sigma-problem.g(p);
        grad = lagGradient(p,sigma*max(shifted,0));
    end

    function grad = lagGradient(p,lambda)
        G = M.lincomb(p,1,problem.egrad(p),-1,problem.gegrad(p,lambda));
        grad = M.egrad2rgrad(p,G);
    end

    function value = kkt(p,lambda)
        g = problem.g(p);
        value = qofree_kkt_value(M.norm(p,lagGradient(p,lambda)),-g,lambda,[], ...
            qofree_manifold_violation(p,M.name()));
    end
end

function [d,ok,iter,negative] = tangentCG(H,shift,g,tol,maxiter,clock,maxtime)
% CG in orthonormal tangent coordinates. On nonpositive curvature,
% Algorithm 4.1 uses the negative gradient instead of a truncated solution.
d = zeros(size(g));
r = -g;
p = r;
rsq = r'*r;
ok = false;
iter = 0;
negative = 0;
for k = 1:maxiter
    if toc(clock) >= maxtime, return; end
    iter = k;
    Hp = H*p+shift*p;
    curvature = p'*Hp;
    if ~isfinite(curvature), return; end
    if curvature <= 0
        negative = (p'*(H*p))/(p'*p);
        return;
    end
    step = rsq/curvature;
    d = d+step*p;
    r = r-step*Hp;
    next = r'*r;
    if ~isfinite(next), return; end
    if sqrt(next) <= tol
        ok = norm(H*d+shift*d+g) <= tol;
        return;
    end
    p = r+(next/rsq)*p;
    rsq = next;
end
end
