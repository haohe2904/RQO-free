%-------------------------- Solve this problem on Onlique Manifold---------
%-------------------------- Measurement of Accuracy -----------------------
close all; clear all; clc;
%%
restoredefaultpath;
addpath(genpath('clients'));
addpath(genpath('connectors'));
addpath(genpath('fix_rank_functions'));
addpath(genpath('manopt'));
addpath(genpath('solvers'));
addpath(genpath('supportingfunctions'));



randstate = 111+1000444433;%
randn('state',double(randstate));
rand('state',double(randstate));

% Set problem size
d = 50;            % [20 30 40 50 60]
s = 15;
Upsilon = 0.5;     % penalty parameter.

% Set Object matrix
A = rand(d,s); C = -A*A';
V = ones(s,1); V = V/norm(V,"fro");


tolKKT = 16;

%% Experiment
options.maxOuterIter = 5000;  % ALM, LQH, LSE, ALMSSN
options.maxiter = 2500;  % QO-free, SQP, RIPM, RIPTRM-tCG
options.maxInnerIter = 200;  % ALM, LQH, LSE and the SQP quadratic subproblem
options.maxtime = 600;  % seconds per solver run
options.tolKKTres = 10^(-tolKKT);
options.verbosity = 3;  % 0 silent, 1 every 100, 2 every iteration, 3 by residual decade
options.outerverbosity = options.verbosity;
options.startingtolgradnorm = max(1e-3, 1e3*options.tolKKTres);
options.endingtolgradnorm = 1e-16;  % ALM, LQH, LSE
options.mineigval_correction = 1e-5;
options.qo_gauss_newton_threshold = 1e-4;  % Exact Hessian at or below this KKT residual.

% Inner iteration budgets
options.almssn.maxCGIter = 300;
options.almssn.maxFirstOrderIter = 300;
options.almssn.maxNewtonIter = 10;
options.riptrm_maxinner = Inf;  % trust-region iterations per barrier subproblem

% RIPM Newton equation
options.KrylovIterMethod = false;
options.KrylovMaxiter = 1000;
options.KrylovTolrelres = 1e-9;

% Global RIPM (Algorithm 5): initial centrality and line search.
options.ripm = struct('heuristic_z_s', true, 'important', 0.03, ...
    'desired_tau_1', 0.1, 'ls_theta', 0.65, 'ls_execute_fun2', true);

% LQH Phase I, used for setting.initialpoint = 'feasible_region'
options.phaseI.maxOuterIter = 30;
options.phaseI.maxInnerIter = 200;
options.phaseI.maxtime = 30;  % seconds per feasibility solve
options.phaseI.tolKKTres = 1e-1;
options.phaseI.startingtolgradnorm = 100;
options.phaseI.endingtolgradnorm = options.phaseI.tolKKTres;
options.phaseI.outerverbosity = options.verbosity;

%________for initial point_____
setting.initialpoint="feasible_region";

%________Setting________
setting.repeat = 1;
setting.row_dim = d;
setting.col_dim = s;

setting.tolKKTres =  options.tolKKTres;
setting.maxOuterIter = options.maxOuterIter;
setting.maxiter = options.maxiter;
setting.maxtime = options.maxtime;
setting.verbosity = options.verbosity;

setting.C = C;

setting.filepath = sprintf('nrep%d_Row%d_Col%d_KKTtol%.1e',...
    setting.repeat,setting.row_dim,setting.col_dim,setting.tolKKTres);

result = client_ob_acc(d, s, Upsilon, V, A, C, options, setting);


