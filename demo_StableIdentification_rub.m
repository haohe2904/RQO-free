% Obara, Okuno and Takeda, Section 5: 20-start robustness comparison.
addpath(fullfile(fileparts(mfilename('fullpath')), 'clients'));
rng('default');
rng(111);
benchmark = 'StableIdentification'; % choose 'Rosenbrock' for Appendix F
start_labels = 'abcdefghijklmnopqrst';
regenerate_initial_points = false;  % true: rerun the authors' RALM Phase I
% Report every target from the same trajectory; stop at the smallest.
kktTargets = [1e-7, 1e-10];

%% Experiment
options = stable_identification_options(benchmark);
options.maxOuterIter = 5000;  % ALM, LQH, LSE, ALMSSN
options.maxiter = 2500;  % QO-free, SQO, RIPM, RIPTRM-tCG
options.maxInnerIter = 200;  % Default subproblem iteration limit
options.maxtime = 600;  % seconds per solver run
options.rubTolerances = kktTargets;
options.tolKKTres = min(kktTargets);
rubResults = struct([]);
options.verbosity = 0;  % 0 silent, 1 every 100, 2 every iteration, 3 by residual decade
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
repeat = numel(result.labels);
rubResults = rub_summary(benchmark,result.methods,kktTargets,result.firstTime);
