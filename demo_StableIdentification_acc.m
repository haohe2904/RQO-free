% Obara, Okuno and Takeda, Section 5: single-start accuracy comparison.
addpath(fullfile(fileparts(mfilename('fullpath')), 'clients'));
rng('default');
rng(111);
benchmark = 'StableIdentification'; % choose 'Rosenbrock' for Appendix F
start_labels = 'a';
regenerate_initial_points = false;  % true: rerun the authors' RALM Phase I
tolKKTres = 18;  % log10 scale

%% Experiment
options = stable_identification_options(benchmark);
options.maxOuterIter = 5000;  % ALM, LQH, LSE, ALMSSN
options.maxiter = 2500;  % QO-free, SQO, RIPM, RIPTRM-tCG
options.maxInnerIter = 200;  % Default subproblem iteration limit
options.maxtime = 600;  % seconds per solver run
options.tolKKTres = 10^(-tolKKTres);
options.verbosity = 3;  % 0 silent, 1 every 100, 2 every iteration, 3 by residual decade
options.outerverbosity = options.verbosity;
options.mineigval_correction = 1e-4;  % Default SQO regularization
options.qo_mineigval_correction = 1e-5;  % QO-free regularization
options.stableBaselines.SQP.mineigval_correction = 3e-3;  % SQO on StableIdentification

% Inner iteration budgets
options.stableBaselines.ALM.maxInnerIter = 300;
options.stableBaselines.LSE.maxInnerIter = 450;
options.almssn.maxCGIter = 1000;
options.almssn.maxInnerIter = 5000;
options.riptrm_maxinner = Inf;  % trust-region iterations per barrier subproblem

% RIPM Newton equation
options.KrylovIterMethod = true;
options.KrylovMaxiter = 1000;
options.KrylovTolrelres = 1e-9;

result = client_stable_identification(benchmark, start_labels, options, regenerate_initial_points);
% Rows: final cost, KKT residual, solver wall time. Columns: result.methods.
accuracy = [result.cost'; result.residual'; result.time'];
for k = 1:numel(result.methods)
    fprintf('Method: %s, Cost: %.12e, KKT residual: %.4e, Time: %.4e\n', ...
        result.methods{k}, accuracy(1,k), accuracy(2,k), accuracy(3,k));
end
