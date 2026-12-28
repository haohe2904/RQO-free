function [x, cost, residual, info, success] = run_qofree_ripm(problem, x0, options, A, eqindices, ineqindices)
% Adapt the QO-free client data to Lai and Yoshise's global RIPM.
% The objective, its derivatives, the manifold and x0 come from the client.
M = problem.M;
isFixedRank = nargin == 6;
if nargin == 3 && all(isfield(problem, {'g','gegrad','gehess','dg'}))
    problem.Euc_ineq = euclideanfactory(numel(problem.g(x0)),1);
    problem.ineq_con = @(x) -problem.g(x);
    problem.barGx = @(x,w) problem.gegrad(x,-w);
    problem.barGxaj = @(x,p) -problem.dg(x,p);
    problem.ehess_barGx = @(x,w,p) problem.gehess(x,-w,p);
    if isstruct(x0)
        % RIPM sums the ambient derivatives as numeric arrays.
        problem.barGx = @(x,w) pack(problem.gegrad(x,-w));
        problem.ehess_barGx = @(x,w,p) pack(problem.gehess(x,-w,p));
        egrad = problem.egrad;
        ehess = problem.ehess;
        problem.egrad = @(x) pack(egrad(x));
        problem.ehess = @(x,p) pack(ehess(x,p));
        n = size(x0.J,2);
        problem.M.egrad2rgrad = @(x,u) M.egrad2rgrad(x,unpack(u,n));
        problem.M.ehess2rhess = @(x,u,v,p) M.ehess2rhess(x,unpack(u,n),unpack(v,n),p);
        problem.M.zerovec = @(varargin) M.zerovec(x0);
    end
elseif nargin == 3
    % Oblique PCA: every entry is nonnegative; each column already has norm one.
    [n, k] = size(x0);
    zero = zeros(n,k);
    problem.Euc_ineq = euclideanfactory(n,k);
    problem.ineq_con = @(X) -X;
    problem.barGx = @(X,Z) -Z;
    problem.barGxaj = @(X,dX) -dX;
    problem.ehess_barGx = @(X,Z,dX) zero;
elseif isFixedRank
    % Fixed rank: evaluate and scatter only the sampled entries in the client.
    eqindices = eqindices(:);
    ineqindices = ineqindices(:);
    zero = zeros(size(A));
    toMatrix = @(X) X.U*X.S*X.V';
    toAmbient = @(X,dX) toMatrix(M.tangent2ambient(X,dX));
    problem.Euc_ineq = euclideanfactory(numel(ineqindices),1);
    problem.ineq_con = @(X) -entries(toMatrix(X),ineqindices);
    problem.barGx = @(X,z) scatterEntries(zero,ineqindices,-z);
    problem.barGxaj = @(X,dX) -entries(toAmbient(X,dX),ineqindices);
    problem.ehess_barGx = @(X,z,dX) zero;
    if ~isempty(eqindices)
        target = A(eqindices);
        problem.Euc_eq = euclideanfactory(numel(eqindices),1);
        problem.eq_con = @(X) entries(toMatrix(X),eqindices)-target;
        problem.barHx = @(X,y) scatterEntries(zero,eqindices,y);
        problem.barHxaj = @(X,dX) entries(toAmbient(X,dX),eqindices);
        problem.ehess_barHx = @(X,y,dX) zero;
    end
    % Match the parameters passed by Boss_1_fixedrank_NLRM.m, not the
    % settings of the separate reliable-entry completion example.
    bossOptions = struct('maxiter', 10000, 'maxtime', 300, 'tolKKTres', 1e-8, ...
        'KrylovIterMethod', true, 'KrylovTolrelres', 1e-9, 'KrylovMaxiter', 1000, ...
        'heuristic_z_s', false, 'gamma', 0.9, 'ls_execute_fun2', false, ...
        'ls_beta', 1e-4, 'ls_theta', 0.5, 'ls_max_steps', 50);
    % Demo-wide budgets take precedence over the fixed-rank defaults.
    options = mergeOptions(bossOptions, options);
    options.rank = size(x0.S,1);
else
    error('QOfree:RIPMInput','Supply an inequality-only benchmark, an oblique problem, or the three fixed-rank data arguments.');
end

% An explicit RIPM-only override may be used in any demo.
if isfield(options, 'ripm')
    overrides = options.ripm;
    options = mergeOptions(rmfield(options, 'ripm'), overrides);
end

ineq = problem.ineq_con;
eq = @(x) [];
if isfield(problem,'eq_con'), eq = problem.eq_con; end
name = M.name();
problem.kktResidual = @(x,gn,z) qofree_kkt_value(gn,ineq(x),z,eq(x), ...
    qofree_manifold_violation(x,name));

% Print from the upstream statistics callback as each iterate is recorded.
% Keep the upstream iteration printer off to avoid duplicate lines.
verbosity = options.verbosity;
options.verbosity = 0;
lastDecade = Inf;
lastPrintedIter = -1;
previousStatsOptions = options;
lastwarnMessage = warning('query','MATLAB:nearlySingularMatrix');
restoreWarning = onCleanup(@() warning(lastwarnMessage)); %#ok<NASGU>

if verbosity > 0
    if isFixedRank
        fprintf('RIPM fixed rank options: CR %d, heuristic init %d, maxiter %d, maxtime %g, tolKKTres %.1e\n', ...
            options.KrylovIterMethod, options.heuristic_z_s, options.maxiter, ...
            options.maxtime, options.tolKKTres);
    end
    options.statsfun = @printLiveStats;
    [x, cost, residual, info, settings] = RIPM(problem, x0, options);
else
    [x, cost, residual, info, settings] = callQuietRIPM(problem, x0, options);
end
success = isfinite(residual) && residual <= options.tolKKTres;
info(end).stop_reason = settings.reason;

if verbosity > 0
    if info(end).iter > 0 && info(end).iter ~= lastPrintedIter
        printIteration(info(end));
    end
    fprintf('RIPM stop: %s (iter %d, KKT residual %.4e, last step %.4e, backtrack-limit hits %d)\n', ...
        settings.reason, info(end).iter, residual, info(end).stepsize, ...
        nnz([info(2:end).ls_max_steps_flag]));
    if isFixedRank
        matrix = toMatrix(x);
        eqResidual = norm(reshape(matrix(eqindices)-A(eqindices),[],1));
        ineqResidual = norm(max(-reshape(matrix(ineqindices),[],1),0));
        fprintf('RIPM fixed rank: equality %.4e, inequality %.4e, sigma_min %.4e, norm(X) %.4e\n', ...
            eqResidual, ineqResidual, min(abs(diag(x.S))), norm(x.S,'fro'));
        if isfield(info,'NTdir_norm')
            fprintf('RIPM Newton solve: last direction norm %.4e, equation residual %.4e\n', ...
                info(end).NTdir_norm, info(end).NTdir_error1);
        end
    end
end
    function stats = printLiveStats(solverProblem, iterate, stats)
        if isfield(previousStatsOptions, 'statsfun')
            stats = applyStatsfun(solverProblem, iterate, [], [], previousStatsOptions, stats);
        end
        decade = floor(log10(stats.KKT_residual));
        if stats.iter > 0 && (verbosity == 2 || (verbosity >= 3 && (stats.iter == 1 || decade < lastDecade)) ...
                || (verbosity == 1 && (stats.iter == 1 || mod(stats.iter,100) == 0)))
            printIteration(stats);
            lastDecade = decade;
            lastPrintedIter = stats.iter;
        end
    end

    function printIteration(stats)
        fprintf('Iter: %d, Cost: %f, KKT residual: %.4e, Time: %.4e\n', ...
            stats.iter, stats.xCurCost, stats.KKT_residual, stats.time);
        if isFixedRank && isfield(stats, 'NTdir_error1')
            matrix = toMatrix(stats.xcurrent);
            eqResidual = norm(entries(matrix,eqindices) - entries(A,eqindices));
            ineqResidual = norm(max(-entries(matrix,ineqindices),0));
            fprintf('  KKT %.12e, merit %.12e, equality %.3e, inequality %.3e\n', ...
                stats.KKT_residual, stats.xCurPhi, eqResidual, ineqResidual);
            if stats.iter > 0
                fprintf(['  Step %.3e, move %.3e, backtracks %d, limit %d, ' ...
                    'Newton residual %.3e, direction norm %.3e, descent cosine %.3e\n'], ...
                    stats.stepsize, stats.dist, stats.ls_iters, stats.ls_max_steps_flag, ...
                    stats.NTdir_error1, stats.NTdir_norm, stats.NTdir_angle);
            end
        end
    end
end

function [x, cost, residual, info, settings] = callQuietRIPM(problem, x0, options)
% The upstream solver prints stop messages even with verbosity zero.
evalc('[x, cost, residual, info, settings] = RIPM(problem, x0, options);');
end


function values = entries(matrix,indices)
values = reshape(matrix(indices),[],1);
end

function matrix = scatterEntries(matrix,indices,values)
matrix(indices) = values;
end

function U = pack(u)
U = [u.J, u.R, u.Q];
end

function u = unpack(U,n)
u = struct('J',U(:,1:n), 'R',U(:,n+1:2*n), 'Q',U(:,2*n+1:end));
end
