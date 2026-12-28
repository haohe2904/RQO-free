function [data, ripm_case] = client_fixedrank_acc(m, n, k, P, A, eqindices, ineqindices, methodoptions, setting)
%% Manifold factory

% Rows: final cost, KKT residual, solver wall time (seconds).
% Columns: QO-free, SQP, ALM, LQH, LSE, RIPM, ALMSSN-LS-I, ALMSSN-LS-II.
data = NaN(3, 8);

M = fixedrankembeddedfactory(m, n, k); % m: # of rows, n: # of cols, k: rank
problem.M = M;

%% Set-up Constraints

%%% nonnegativity (ineq) and equality (eq)
[eqnum,~] = size(eqindices);
[ineqnum,~] = size(ineqindices);

eq_constraints_cost = cell(eqnum,1);
eq_constraints_grad = cell(eqnum,1);
eq_constraints_hess = cell(eqnum,1);
nn_constraints_cost = cell(ineqnum, 1);
nn_constraints_grad = cell(ineqnum, 1);
nn_constraints_hess = cell(ineqnum, 1);

for i = 1 : eqnum
    [row,col] = ind2sub([m,n],eqindices(i));
    eq_constraints_cost{i} = @(Y) eqcostfun(Y, row, col);

    constraintgrad = zeros(m, n);
    constraintgrad(row, col) = 1;
    eq_constraints_grad{i} = @(U) constraintgrad;
            
    constrainthess = zeros(m, n);
    eq_constraints_hess{i} = @(X, U) constrainthess;
end

for j = 1 : ineqnum
    [row,col] = ind2sub([m,n],ineqindices(j));
    nn_constraints_cost{j} = @(Y) nncostfun(Y, row, col);

    constraintgrad = zeros(m, n);
    constraintgrad(row, col) = -1;
    nn_constraints_grad{j} = @(U) constraintgrad;
            
    constrainthess = zeros(m, n);
    nn_constraints_hess{j} = @(X, U) constrainthess;
end


function val = nncostfun(Y, row, col)
    Vt = Y.V.';
    val = - Y.U(row,:) * Y.S * Vt(:,col);
end

function val = eqcostfun(Y, row, col)
    Vt = Y.V.';
    val = Y.U(row,:) * Y.S * Vt(:,col) - A(row,col);
end

ineq_constraints_cost = nn_constraints_cost;
ineq_constraints_grad = nn_constraints_grad;
ineq_constraints_hess = nn_constraints_hess;

% constraints setting
problem.ineq_constraint_cost = ineq_constraints_cost;
problem.ineq_constraint_grad = ineq_constraints_grad;
problem.ineq_constraint_hess = ineq_constraints_hess;

problem.eq_constraint_cost = eq_constraints_cost;
problem.eq_constraint_grad = eq_constraints_grad;
problem.eq_constraint_hess = eq_constraints_hess;

     
condet = constraintsdetail(problem);

%% Setting a objective function
% Note that the observed elements (used as equality constraints) are
% eliminated when constructing the objective function.

% Define the problem cost function. The input X is a structure with
% fields U, S, V representing a rank k matrix as U*S*V'.
% f(X) = 1/2 * || P.*(X-A) ||^2
PA = P .* A;

problem.cost = @objcost;
function f = objcost(X)
    % Note that it is very much inefficient to explicitly construct the
    % matrix X in this way. Seen as we only need to know the entries
    % of Xmat corresponding to the mask P, it would be far more
    % efficient to compute those only.
    Xmat = X.U*X.S*X.V';
    f = .5*norm( P.*Xmat - PA , 'fro')^2;
end

% Define the Euclidean gradient of the cost function, that is, the
% gradient of f(X) seen as a standard function of X.
% nabla f(X) = P.*(X-A)
problem.egrad = @eobjgrad;
function G = eobjgrad(X)
    % Same comment here about Xmat.
    Xmat = X.U*X.S*X.V';
    G = P.*Xmat - PA;
end

% Define the Euclidean Hessian of the cost at X, along H, where H is
% represented as a tangent vector: a structure with fields Up, Vp, M.
% This is the directional derivative of nabla f(X) at X along Xdot:
% nabla^2 f(X)[Xdot] = P.*Xdot
problem.ehess = @euclidean_objhessian;
function ehess = euclidean_objhessian(X, H)
    % The function tangent2ambient transforms H (a tangent vector) into
    % its equivalent ambient vector representation. The output is a
    % structure with fields U, S, V such that U*S*V' is an mxn matrix
    % corresponding to the tangent vector H. Note that there are no
    % additional guarantees about U, S and V. In particular, U and V
    % are not orthonormal.
    ambient_H = problem.M.tangent2ambient(X, H);
    Xdot = ambient_H.U*ambient_H.S*ambient_H.V';
    % Same comment here about explicitly constructing the ambient
    % vector as an mxn matrix Xdot: we only need its entries
    % corresponding to the mask P, and this could be computed
    % efficiently.
    ehess = P.*Xdot;
end

%     DEBUG only
%      figure;
%      checkgradient(problem);
%      figure;
%      checkhessian(problem); 


%% Generating x0 such that it is strictly feasible.
if strcmp(setting.initialpoint, "eye")
    x0 = struct();
    x0.U = [eye(k);zeros(m-k,k)];
    x0.S = eye(k);
    x0.V = [eye(k);zeros(n-k,k)];
    
elseif strcmp(setting.initialpoint, "feasible_region")
    % Fit the original observations during LQH initialization.
    feasible_problem = problem;
  %  feasible_x0 = M.rand();
    feasible_options.maxOuterIter = 200;
    feasible_options.maxtime = 40;  % 40
    feasible_options.outerverbosity = 1;  % 1
    feasible_options.tolKKTres = 10^(-2);  
    feasible_options.startingtolgradnorm = 1;
    feasible_options.endingtolgradnorm = feasible_options.tolKKTres;
    if isfield(methodoptions, 'phaseI')
        feasible_options = mergeOptions(feasible_options, methodoptions.phaseI);
    end
    
    
    fprintf('Starting LQH to calculate a strictly feasible point\n');
    B=A;
    A=0.5*A;
    l = 0;
    while l < 10
    feasible_x0 = M.rand();
    [x0, ~, ~] = exactpenaltyViaSmoothinglqh(feasible_problem, feasible_x0, feasible_options);
    A=B;
    tag=0;
    if condet.has_ineq_cost
        for i=1:condet.n_ineq_constraint_cost
            ineqcosthandle = problem.ineq_constraint_cost{i};
            ineqcost=ineqcosthandle(x0);
            if ineqcost>=0
                tag = tag + 1; l = l + 1;
                continue;
            end
        end
    end
    if condet.has_eq_cost
        for i=1:condet.n_eq_constraint_cost
            eqcosthandle = problem.eq_constraint_cost{i};
            eqcost=eqcosthandle(x0);
            if eqcost>=0
                tag = tag + 1; l = l + 1;
                continue;
            end
        end
    end
    if tag==0
        break;
    end
    end 
    
else
    x0 = M.rand();
    l = 11;
end
setting.x0 = x0.U * x0.S * x0.V';
%A=B;
if l >= 10
    [x0.U, x0.S, x0.V] = svds(0.1*A, k);
end

%% Calculating by solvers

options = methodoptions;
caseFile = '';
if isfield(options, 'ripm_case_file')
    caseFile = options.ripm_case_file;
    options = rmfield(options, 'ripm_case_file');
end

% fprintf('Starting QP_free \n');
% [xfinal, costfinal, residual,stopreason] = QP_free_rank2(m, n, k, P, A, eqindices, ineqindices, x0, options);

fprintf('Starting QP_free_mex \n');
starttime = tic;
 [xfinal, costfinal, residual,stopreason] = QP_free_rank2_mex(m, n, k, P, A, eqindices, ineqindices, x0, options);
elapsed = toc(starttime);
data(:,1) = [problem.cost(xfinal); residual; elapsed];
% 
fprintf('Starting Riemannian SQP \n');
starttime = tic;
[xfinal, costfinal, residual, info,~, ~] = SQP(problem, x0, options);
elapsed = toc(starttime);
data(:,2) = [problem.cost(xfinal); residual; elapsed];

fprintf('Starting ALM \n');
starttime = tic;
[xfinal, info, residual, stopreason] = almbddmultiplier(problem, x0, options);
elapsed = toc(starttime);
data(:,3) = [problem.cost(xfinal); residual; elapsed];

fprintf('Starting LQH \n');
starttime = tic;
[xfinal, info, residual, stopreason] = exactpenaltyViaSmoothinglqh(problem, x0, options);
elapsed = toc(starttime);
data(:,4) = [problem.cost(xfinal); residual; elapsed];

fprintf('Starting LSE \n');
starttime = tic;
[xfinal, info, residual, stopreason] = exactpenaltyViaSmoothinglse(problem, x0, options);
elapsed = toc(starttime);
data(:,5) = [problem.cost(xfinal); residual; elapsed];

    
fprintf('Starting RIPM \n');
if nargout > 1 || ~isempty(caseFile)
    % Capture the exact MATLAB data and state immediately before calling RIPM.
    ripm_case = struct('A', A, 'P', P, 'eqindices', eqindices, ...
        'ineqindices', ineqindices, 'x0', x0, 'options', options, 'rng_state', rng);
    if ~isempty(caseFile)
        save(caseFile, 'ripm_case');
        fprintf('Saved RIPM inputs to %s\n', caseFile);
    end
end
starttime = tic;
[xfinal, costfinal, residual, ripmInfo] = ...
    run_qofree_ripm(problem, x0, options, A, eqindices, ineqindices);
elapsed = toc(starttime);
data(:,6) = [costfinal; residual; elapsed];

almssn = run_qofree_almssn(problem, x0, options, A, eqindices, ineqindices);
data(:,7:8) = [[almssn.cost]; [almssn.residual]; [almssn.time]];
if nargout > 1
    ripm_case.info = ripmInfo;
    ripm_case.xfinal = xfinal;
end
end