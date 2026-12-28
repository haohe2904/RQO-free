function [xfinal,info, residual, stopreason] = exactpenaltyViaSmoothinglse (problem0, x0, options)
    % The following code is based on that on https://github.com/losangle/Optimization-on-manifolds-with-extra-constraints
    % Symbol # in comments is added on newly added parts or modifications.
    Time = tic;
    stopreason = 0;
    condet = constraintsdetail(problem0);
    
    % Outer Loop Setting
    localdefaults.rho = 1;
    localdefaults.thetarho = 0.3;
    localdefaults.maxOuterIter = 300;
    localdefaults.numOuterItertgn = 30;
    localdefaults.startingepsilon = 1e-1;
    localdefaults.endingepsilon = 1e-6;
    localdefaults.outerverbosity = 1;  % #verbosity for outer loops
    localdefaults.tolKKTres = 1e-8; % #a stopping criterion
    localdefaults.minstepsize = 1e-8;  % #
    % Inner Loop Setting
    localdefaults.maxInnerIter = 200;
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
    
    %
    
    tolgradnorm = options.startingtolgradnorm;
    thetatolgradnorm = nthroot(options.endingtolgradnorm/options.startingtolgradnorm, options.numOuterItertgn);
    theta_epsilon = nthroot(options.endingepsilon/options.startingepsilon, options.numOuterItertgn);
    
    M = problem0.M;
    xCur = x0;
    xPrev = xCur;
    epsilon = options.startingepsilon;
    rho = options.rho;
    
    
    % #For savestats
    xCurMaxLagMult = maxabsLagrangemultipliers(xCur, problem0, epsilon);
    gradfun = @(X) grad_exactpenalty(X, problem0, rho);
    xCurResidual = KKT_residual();
    if isfield(options,'rubRecord'), options.rubRecord(xCurResidual); end
    %
    
    OuterIter = 0;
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
        
        costfun = @(X) cost_exactpenalty(X, problem0, rho);
        gradfun = @(X) grad_exactpenalty(X, problem0, rho);
        problem.cost = costfun;
        problem.grad = gradfun;
        problem.M = M;
        
        inneroptions.tolgradnorm = tolgradnorm;
        inneroptions.verbosity = 0;
        inneroptions.maxiter = options.maxInnerIter;
        inneroptions.minstepsize = options.minstepsize;
        inneroptions.maxtime = max(0,options.maxtime-toc(Time));
        
        [xCur, ~, innerInfo] = rlbfgs(problem, xCur, inneroptions);
        % Count the initial inner check once if no update was needed.
        subiter = subiter + max(1, innerInfo(end).iter);
        
        % #For savestats
        xCurMaxLagMult = maxabsLagrangemultipliers(xCur, problem0, epsilon);
        xCurResidual = KKT_residual();
        if isfield(options,'rubRecord'), options.rubRecord(xCurResidual); end
        
        % #Calculating the distance for savestats
        if contains(problem0.M.name(),'Stiefel') 
            dist = norm(xCur - xPrev, 'fro');
        elseif contains(problem0.M.name(),'rank')  % #only for 'fixedrankembeddedfactory'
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
        
        % #According to Proposition 4.2 in [Liu and Boumal, 2019], we turn
        % off the following update.
        %if stats.maxviolation > epsilon
        %    rho = rho/options.thetarho;
        %end
        %
        
        % #Update check
        oldeps = epsilon;
        oldtolgradnorm = tolgradnorm;
        %
        
        epsilon  = max(options.endingepsilon, theta_epsilon * epsilon);
        tolgradnorm = max(options.endingtolgradnorm, tolgradnorm * thetatolgradnorm);
        
        [lastPrinted,printedDecade] = print_inner_progress(stats, ...
            options.outerverbosity,lastPrinted,printedDecade,false);

        % #Stopping criteria
        if xCurResidual < options.tolKKTres && tolgradnorm <= options.endingtolgradnorm
            %fprintf("KKT residual and tolgradnorm tolerance reached\n")
            break;
        elseif dist == 0 && (epsilon == oldeps) && (tolgradnorm == oldtolgradnorm)  % #nothing changed, meaning that the alg. keeps producing the same point hereafter.          
            %fprintf("Any parameter did not change\n")
            break; 
        elseif xCurResidual < options.tolKKTres
            %fprintf("KKT residual tolerance reached\n")
            stopreason = 1;
            break;
        end
        %
        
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
            stats.dist = NaN;  % #
        else
            stats.time = toc(Time);
            stats.dist = dist;  % #
        end
        [maxviolation, meanviolation, costCur] = evaluation(problem0, x, condet);
        stats.maxviolation = maxviolation;
        stats.meanviolation = meanviolation;
        stats.cost = costCur;
        % #Information on Lagrange multipliers and KKT residual
        stats.maxabsLagMult = xCurMaxLagMult; 
        stats.KKT_residual = xCurResidual; 
        %
    end

    function val = cost_exactpenalty(x, problem, rho)
        val = getCost(problem, x);
        if batchInequalities
            c = -problem.g(x);
            smooth = max(0,c) + epsilon*log1p(exp(-abs(c)/epsilon));
            val = val + rho*sum(smooth);
            return;
        end
        % Adding ineq constraint cost
        if condet.has_ineq_cost
            for numineq = 1 : condet.n_ineq_constraint_cost
                costhandle = problem.ineq_constraint_cost{numineq};
                cost_at_x = costhandle(x);
                s = max(0, cost_at_x);
                additional_cost = s + epsilon * log( exp((cost_at_x - s)/epsilon) + exp(-s/epsilon));
                val = val + rho * additional_cost;
            end
        end
        % Eq constraint cost
        if condet.has_eq_cost
            for numeq = 1 : condet.n_eq_constraint_cost
                costhandle = problem.eq_constraint_cost{numeq};
                cost_at_x = costhandle(x);
                s = max(-cost_at_x, cost_at_x);
                additional_cost = s + epsilon * log( exp((cost_at_x - s)/epsilon) + exp((-cost_at_x-s)/epsilon));
                val = val + rho * additional_cost;
            end
        end
    end

    function val = grad_exactpenalty(x, problem, rho)
        val = getGradient(problem, x);
        if batchInequalities
            c = -problem.g(x);
            expc = exp(min(c,0)/epsilon);
            weights = rho*expc./(expc+exp(-max(c,0)/epsilon));
            contribution = M.egrad2rgrad(x,problem.gegrad(x,-weights));
            val = M.lincomb(x,1,val,1,contribution);
            return;
        end
        if condet.has_ineq_cost
            for numineq = 1 : condet.n_ineq_constraint_cost
                costhandle = problem.ineq_constraint_cost{numineq};            
                cost_at_x = costhandle(x);
                s = max(0, cost_at_x);
                gradhandle = problem.ineq_constraint_grad{numineq};
                constraint_grad = gradhandle(x);
                constraint_grad = problem.M.egrad2rgrad(x, constraint_grad);
                coef = rho * exp((cost_at_x-s)/epsilon)/(exp((cost_at_x-s)/epsilon)+exp(-s/epsilon));
                val = problem.M.lincomb(x, 1, val, coef, constraint_grad);
            end
        end
        if condet.has_eq_cost
            for numineq = 1 : condet.n_eq_constraint_cost
                costhandle = problem.eq_constraint_cost{numineq};            
                cost_at_x = costhandle(x);
                s = max(-cost_at_x, cost_at_x);
                gradhandle = problem.eq_constraint_grad{numineq};
                constraint_grad = gradhandle(x);
                constraint_grad = problem.M.egrad2rgrad(x, constraint_grad);
                coef = rho * (exp((cost_at_x-s)/epsilon)-exp((-cost_at_x-s)/epsilon))/(exp((cost_at_x-s)/epsilon)+exp((-cost_at_x-s)/epsilon));
                val = problem.M.lincomb(x, 1, val, coef, constraint_grad);
            end 
        end
    end

    % #Computing KKT residual at the current iterate
    function val = KKT_residual()
        [c,h] = qofree_constraint_values(problem0,xCur,condet);
        shift = max(c,0);
        expc = exp((c-shift)/epsilon);
        lambda = rho*expc./(expc+exp(-shift/epsilon));
        val = qofree_kkt_value(M.norm(xCur,gradfun(xCur)),c,lambda,h, ...
            qofree_manifold_violation(xCur,M.name()));
    end

    % #Computing the maximum among the absolute values of Lagrange multiplies.
    function val = maxabsLagrangemultipliers(x, problem, u)
        val = -1; % #meaning no constraints
        if condet.has_ineq_cost
            for numineq = 1: condet.n_ineq_constraint_cost
                costhandle = problem.ineq_constraint_cost{numineq};            
                cost_at_x = costhandle(x);
                lambda = 1 / ( 1 + exp(- cost_at_x / u) );
                val = max(val, abs(lambda));
            end
        end
        if condet.has_eq_cost
            for numineq = 1: condet.n_eq_constraint_cost
                costhandle = problem.eq_constraint_cost{numineq};            
                cost_at_x = costhandle(x);
                exp_plus = exp(cost_at_x / u);
                exp_minus = exp(-cost_at_x / u);
                gamma = (exp_plus - exp_minus) / (exp_plus + exp_minus);
                val = max(val, abs(gamma));
            end 
        end
    end

end
