function data = client_ob_rub(n, k, Sigma, V, A, C, options, setting)
%% Manifold factory.
problem.M = obliquefactory(n,k);

%% Set-up objective function.
VVt=V*V';
problem.cost = @(X) trace(X'*C*X)+Sigma*(norm(X*V,'fro')^2-1);
problem.egrad = @(X) 2*C*X+2*Sigma*X*(VVt);
problem.ehess = @(X,dX) 2*C*dX+2*Sigma*dX*(VVt);


%% Set-up constraints.
ineqnum = n*k;
constraints_cost = cell(ineqnum, 1);
constraints_grad = cell(ineqnum, 1);
constraints_hess = cell(ineqnum, 1);

nnconst_idx = 1;
for row = 1: n
    for col = 1: k
        % cost
        constraints_cost{nnconst_idx} = @(Y) -Y(row, col);
        % egrad
        constraintgrad = zeros(n, k);
        constraintgrad(row, col) = -1;
        constraints_grad{nnconst_idx} = @(U) constraintgrad;
        % ehess
        constrainthess = zeros(n, k);
        constraints_hess{nnconst_idx} = @(X, U) constrainthess;
        nnconst_idx = nnconst_idx + 1;
    end
end

problem.ineq_constraint_cost = constraints_cost;
problem.ineq_constraint_grad = constraints_grad;
problem.ineq_constraint_hess = constraints_hess;

% The timing demos use exactly the same Phase I, then skip all solvers.
initOnly = isfield(setting,'initOnly') && setting.initOnly;
paired = initOnly && isfield(setting,'initMethod');
if initOnly
    initClock = tic;
end
%%%% setting.initialpoint by LQH
if strcmp(setting.initialpoint, "feasible_region")
    %fprintf('Starting LQH to calculate a strictly feasible point\n');
    feasible_problem.M = problem.M;
    feasible_problem.cost = problem.cost;
    feasible_problem.egrad = problem.egrad;
    feasible_problem.ehess = problem.ehess;
    feasible_problem.ineq_constraint_cost = constraints_cost;
    feasible_problem.ineq_constraint_grad = constraints_grad;
    feasible_problem.ineq_constraint_hess = constraints_hess;

    feasible_options.tolKKTres = 10^(-1); 
    feasible_options.maxOuterIter = 30; 
    feasible_options.maxiter = 30;  
    feasible_options.maxtime = 30;  
    feasible_options.verbosity = 1;  %            
    feasible_options.KrylovIterMethod = 0;       
    feasible_options.startingtolgradnorm = max(1e-3, 10^(-1 + 3)); 
    feasible_options.endingtolgradnorm = 10^(-1);
    feasible_options.outerverbosity = options.verbosity;
    if isfield(options, 'phaseI')
        feasible_options = mergeOptions(feasible_options, options.phaseI);
    end
    if paired
        feasible_x0 = setting.initStarts{1};
    else
        feasible_x0 = problem.M.rand();
    end
    if paired && setting.initMethod == 2
        % Only LS-I. Its inner solver retains its own benchmark defaults.
        feasible_options.verbosity = 0;
        feasible_options.almssn = struct('variants',1);
        runI = run_qofree_almssn(feasible_problem,feasible_x0,feasible_options);
        x0 = runI.x;
    else
        [x0, ~, ~] = exactpenaltyViaSmoothinglqh(feasible_problem, feasible_x0, feasible_options);
    end
    x0=abs(x0);
    
else
    x0=problem.M.rand();
    x0=abs(x0);
end


if initOnly
    data.seconds = toc(initClock);
    if paired, data.initMethod = setting.initMethod; end
    data.attempts = 1;
    % A zero entry is feasible but not strictly positive.
    data.strict = all(isfinite(x0(:))) && all(x0(:) > 0);
    return;
end

%% Calculating by solvers
solve = @(opts) QP_free_Oblique(n,k,A,C,x0,opts);
data = rub_compare(problem,x0,options,solve);
end
