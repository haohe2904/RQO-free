function [xfinal, info, residual, stopreason] = almbddmultiplier(problem0, x0, options)
    % The following code is based on that on https://github.com/losangle/Optimization-on-manifolds-with-extra-constraints
    % Symbol # in comments is added on newly added parts or modifications.
    Time = tic;
    stopreason = 0;
    condet = constraintsdetail(problem0);
    
    % Outer Loop Setting
    localdefaults.rho = 1;
    localdefaults.lambdas = ones(condet.n_ineq_constraint_cost, 1);
    localdefaults.gammas = ones(condet.n_eq_constraint_cost, 1);
    localdefaults.bound = 20;
    localdefaults.tau = 0.8;
    localdefaults.thetarho = 0.3;
    localdefaults.maxOuterIter = 300;
    localdefaults.numOuterItertgn = 30;
    localdefaults.outerverbosity = 1;  % #verbosity for outer loops
    localdefaults.tolKKTres = 1e-8;  % #a stopping criterion
    localdefaults.minstepsize = 1e-8;  % #
    % Inner Loop Setting
    localdefaults.maxInnerIter = 200;
    localdefaults.almInnerSolver = @rlbfgs;
    localdefaults.startingtolgradnorm = 1e-3;
    localdefaults.endingtolgradnorm = 1e-6;
    
    localdefaults = mergeOptions(getGlobalDefaults(), localdefaults);
    if ~exist('options', 'var') || isempty(options)
        options = struct();
    end
    options = mergeOptions(localdefaults, options);
    batchInequalities = isfield(options,'stableBatchInequalities') && ...
        options.stableBatchInequalities && condet.has_ineq_cost && ~condet.has_eq_cost;
    inneroptions = struct();
    if isfield(options,'innerMemory')
        inneroptions.memory = options.innerMemory;
    end
    
    tolgradnorm = options.startingtolgradnorm;
    thetatolgradnorm = nthroot(options.endingtolgradnorm/options.startingtolgradnorm, options.numOuterItertgn);
    
    %
    
    lambdas = options.lambdas;
    gammas = options.gammas;
    rho = options.rho;
    oldacc = Inf;
    M = problem0.M;
    xCur = x0;
    xPrev = xCur;
    OuterIter = 0;
    
    % #For savestats
    gradLagfun = @(X) grad_alm(X, problem0, rho, lambdas, gammas);
    multiplierEstimate = @(c) max(0,rho*c+lambdas);
    xCurLagGrad = gradLagfun(xCur);
    xCurLagGradNorm = problem0.M.norm(xCur, xCurLagGrad);
    xCurMaxLagMult = maxabsLagrangemultipliers(lambdas, gammas);
    xCurResidual = KKT_residual();
    if isfield(options,'rubRecord'), options.rubRecord(xCurResidual); end
    %
    
    subiter = 0;
    lastPrinted = -1;
    printedDecade = Inf;
    stats = savestats(x0);
    info(1) = stats;
    if options.maxOuterIter > 0
        info(min(10000, options.maxOuterIter+1)).iter = [];
    end
    
    while OuterIter < options.maxOuterIter && toc(Time) < options.maxtime
        OuterIter = OuterIter + 1;
        % #Verbosity modified
        % if options.outerverbosity >= 2
        %     fprintf('Iteration: %d    ', OuterIter);
        % elseif options.outerverbosity == 1 && mod(OuterIter, 100) == 0 
        %     fprintf('Iteration: %d    ', OuterIter);
        % end
        %
        
        costfun = @(X) cost_alm(X, problem0, rho, lambdas, gammas);
        gradfun = @(X) grad_alm(X, problem0, rho, lambdas, gammas);
        problem.cost = costfun;
        problem.grad = gradfun;
        problem.M = M;
        if isfield(problem0, 'validtangent')
            problem.validtangent = problem0.validtangent;
        end
        inneroptions.tolgradnorm = tolgradnorm;
        inneroptions.verbosity = 0;
        inneroptions.maxiter = options.maxInnerIter;
        inneroptions.minstepsize = options.minstepsize;
        inneroptions.maxtime = max(0,options.maxtime-toc(Time));
        
         
        [xCur, ~, innerinfo] = options.almInnerSolver(problem, xCur, inneroptions);
        % Count the initial inner check once if no update was needed.
        subiter = subiter + max(1, innerinfo(end).iter);
        
        % #For KKT_residual()
        gradLagfun = gradfun;
        multiplierEstimate = @(c) max(0,rho*c+lambdas);
        %
        
        % #Updating flag for stopping algorithm
        updateflag_rho = false;
        updateflag_Lagmult = false;
        %
        
        % Update Multipliers
        newacc = 0;
        for iterineq = 1 : condet.n_ineq_constraint_cost
            costhandler = problem0.ineq_constraint_cost{iterineq};
            cost_iter = costhandler(xCur);
            newacc = max(newacc, abs(max(-lambdas(iterineq)/rho, cost_iter)));
            
            % #Update check 1
            newlambda = min(options.bound, max(lambdas(iterineq) + rho * cost_iter, 0));
            if lambdas(iterineq) ~= newlambda
                lambdas(iterineq) = newlambda;
                updateflag_Lagmult = true;
            end
            %
        end
        
        for itereq = 1 : condet.n_eq_constraint_cost
            costhandler = problem0.eq_constraint_cost{itereq};
            cost_iter = costhandler(xCur);
            newacc = max(newacc, abs(cost_iter));
            
            % #Update check 2
            newgamma = min(options.bound, max(-options.bound, gammas(itereq) + rho * cost_iter));
            if gammas(itereq) ~= newgamma
                gammas(itereq) = newgamma;
                updateflag_Lagmult = true;
            end
            %
        end
        
        if OuterIter == 1 || newacc > options.tau * oldacc
            rho = rho/options.thetarho;
            updateflag_rho = true;
        end
        oldacc = newacc;
        oldtolgradnorm = tolgradnorm;
        tolgradnorm = max(options.endingtolgradnorm, tolgradnorm * thetatolgradnorm);
        
        
        % #Information for savestats
        xCurLagGrad = gradLagfun(xCur);
        xCurLagGradNorm = problem0.M.norm(xCur, xCurLagGrad);
        xCurMaxLagMult = maxabsLagrangemultipliers(lambdas, gammas);
        xCurResidual = KKT_residual();
        if isfield(options,'rubRecord'), options.rubRecord(xCurResidual); end
        %
        
        % #Calculating the distance for savestats
        if contains(problem0.M.name(),'Stiefel') 
            dist = norm(xCur - xPrev, 'fro');
        elseif contains(problem0.M.name(),'rank')  % #only assuming for 'fixedrankembeddedfactory'
            if ~exist('xCurmat', 'var')
                xCurmat = xCur.U * xCur.S * xCur.V';
            end    
            xPrevmat = xPrev.U * xPrev.S * xPrev.V';
            dist = norm(xCurmat - xPrevmat, 'fro');
            xCurmat = xPrevmat;
        else
            dist = problem0.M.dist(xCur, xPrev);
        end
        %
        
        % Save stats
        stats = savestats(xCur);
        info(OuterIter+1) = stats;
        [lastPrinted,printedDecade] = print_inner_progress(stats, ...
            options.outerverbosity,lastPrinted,printedDecade,false);

        % #Stopping criteria
        if xCurResidual < options.tolKKTres && tolgradnorm <= options.endingtolgradnorm  % #stopping criterion based on KKT_residual()
            %fprintf("KKT Residual and tolgradnorm tolerance reached\n")
            break;
        elseif dist == 0 && ~(updateflag_rho) && ~(updateflag_Lagmult) ...
                && (tolgradnorm == oldtolgradnorm)  % #nothing changed, meaning that the algo. keeps producing the same point hereafter.
            %fprintf("Any parameter did not change\n")
            break; 
        elseif ~isfinite(xCurResidual)
            break;
        elseif xCurResidual < options.tolKKTres % #stopping criterion based on KKT_residual()
            %fprintf("KKT Residual tolerance reached\n")
            stopreason = 1;
            break;
        end
        %
        
        % The original one remains here, just in case
        % if norm(xPrev-xCur, 'fro') < options.minstepsize && tolgradnorm <= options.endingtolgradnorm
        %     break;
        % end
        
        
        xPrev = xCur;
    end
    info = info(1: OuterIter+1);
    
    residual = info(end).KKT_residual;
    print_inner_progress(info(end),options.outerverbosity,lastPrinted,printedDecade,true);

    xfinal = xCur;

    function stats = savestats(x)
        stats.iter = OuterIter;
        stats.subiter = subiter;
        if stats.iter == 0
            stats.time = 0;
            stats.dist = NaN; % #
        else
            stats.time = toc(Time);
            stats.dist = dist;
        end
        stats.rho = rho;
        [maxviolation, meanviolation, costCur] = evaluation(problem0, x, condet);
        stats.maxviolation = maxviolation;
        stats.meanviolation = meanviolation;
        stats.cost = costCur;
        % #Information on Lagrange multipliers and KKT residual
        stats.maxabsLagMult = xCurMaxLagMult;
        stats.KKT_residual = xCurResidual;
        %
        stats.LagGradNorm = xCurLagGradNorm;
    end
    
    function val = cost_alm(x, problem, rho, lambdas, gammas)
        if isfield(problem, 'valid') && ~problem.valid(x)
            val = Inf;
            return;
        end
        val = getCost(problem, x);
        if batchInequalities
            shifted = max(0,lambdas/rho-problem.g(x));
            val = val + (rho/2)*(shifted'*shifted);
        elseif condet.has_ineq_cost
            for numineq = 1: condet.n_ineq_constraint_cost
                costhandle = problem.ineq_constraint_cost{numineq};
                cost_numineq = costhandle(x);
                val = val + (rho/2) * (max(0, lambdas(numineq)/rho + cost_numineq)^2);
            end
        end
        
        if condet.has_eq_cost
            for numeq = 1: condet.n_eq_constraint_cost
                costhandle = problem.eq_constraint_cost{numeq};
                cost_numeq = costhandle(x);
                val = val + (rho/2) * (gammas(numeq)/rho + cost_numeq)^2;
            end
        end
        if ~isfinite(val)
            val = Inf;
        end
    end

    function val = grad_alm(x, problem, rho, lambdas, gammas)
        val = getGradient(problem, x);
        if batchInequalities
            weights = max(0,lambdas-rho*problem.g(x));
            contribution = M.egrad2rgrad(x,problem.gegrad(x,-weights));
            val = M.lincomb(x,1,val,1,contribution);
            return;
        end
        if condet.has_ineq_cost
            for numineq = 1: condet.n_ineq_constraint_cost
                costhandle = problem.ineq_constraint_cost{numineq};
                cost_numineq = costhandle(x);
                if (cost_numineq + lambdas(numineq)/rho > 0)
                    gradhandle = problem.ineq_constraint_grad{numineq};
                    constraint_grad = gradhandle(x);
                    constraint_grad = problem.M.egrad2rgrad(x, constraint_grad);
                    val = problem.M.lincomb(x, 1, val, cost_numineq * rho + lambdas(numineq), constraint_grad);
                end
            end
        end
        
        if condet.has_eq_cost
            for numeq = 1:condet.n_eq_constraint_cost
                costhandle = problem.eq_constraint_cost{numeq};
                cost_numeq = costhandle(x);
                gradhandle = problem.eq_constraint_grad{numeq};
                constraint_grad = gradhandle(x);
                constraint_grad = problem.M.egrad2rgrad(x, constraint_grad);
                val = problem.M.lincomb(x, 1, val, cost_numeq * rho + gammas(numeq), constraint_grad);
            end
        end
    end

    % #Computing KKT residual at the current iterate
    function val = KKT_residual()
        [c,h] = qofree_constraint_values(problem0,xCur,condet);
        lambda = multiplierEstimate(c);
        val = qofree_kkt_value(xCurLagGradNorm,c,lambda,h, ...
            qofree_manifold_violation(xCur,M.name()));
    end

    function val = maxabsLagrangemultipliers(lambdas, gammas)
       val = -1; % #meaning no constraints
       if condet.has_ineq_cost
            for numineq = 1: condet.n_ineq_constraint_cost
                val = max(val, abs(lambdas(numineq)));
            end
        end
        
        if condet.has_eq_cost
            for numeq = 1:condet.n_eq_constraint_cost
                val = max(val, abs(gammas(numeq)));
            end
        end
    end

end
