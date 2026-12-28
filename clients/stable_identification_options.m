function options = stable_identification_options(benchmark)
% Project paths and detailed solver settings shared by both benchmark demos.
if nargin < 1, benchmark = 'StableIdentification'; end
root = fileparts(fileparts(mfilename('fullpath')));
paths = {'connectors','manopt','solvers','supportingfunctions','fix_rank_functions'};
for k = 1:numel(paths)
    addpath(genpath(fullfile(root, paths{k})));
end

options.startingtolgradnorm = 1e-3;
options.endingtolgradnorm = 1e-14;  % ALM, LQH, LSE

% SQO, Liu–Boumal RALM, and the two REPM smoothers on StableIdentification.
options.stableBaselines = stable_identification_baselines();

% Tuned ALMSSN settings for stable system identification.
options.almssn.sigmaFactor = 1.25;  % Penalty increase factor
options.almssn.tau = 0.9;  % Required feasibility contraction before increasing the penalty
options.almssn.ls1.forcingExponent = 0.15;
options.almssn.ls2 = struct('forcingExponent',0.15,'shiftExponent',0.5, ...
    'shiftScale',4,'shiftDecay',1,'lineSearchMu',0.1,'maxBacktrack',1);

% Global RIPM (Algorithm 5): initial centrality and line search.
if strcmp(benchmark, 'Rosenbrock')
    options.ripm = struct('heuristic_z_s', false, 'gamma', 0.9, ...
        'ls_beta', 1e-4, 'ls_theta', 0.5);
else
    options.ripm = struct('heuristic_z_s', true, 'important', 0.03, ...
        'desired_tau_1', 0.1, 'ls_theta', 0.65, 'ls_execute_fun2', true);
end

% RALM Phase I, used when regenerate_initial_points is true
options.phaseI.maxAttempts = 10;
options.phaseI.maxOuterIter = 4;
options.phaseI.maxInnerIter = 200;
options.phaseI.maxtime = 100;  % seconds per attempt
options.phaseI.tolKKTres = 1e-2;
options.phaseI.startingtolgradnorm = 1e-3;
options.phaseI.endingtolgradnorm = 1e-6;
end
