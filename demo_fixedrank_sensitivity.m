function results = demo_fixedrank_sensitivity(repeats,makePlot)
% Sweep nu, sigma, and tau in the fixed-rank QO-free MEX solver.
%   results = demo_fixedrank_sensitivity() averages over ten randomly generated instances.
%   results = demo_fixedrank_sensitivity(1,false) runs without plotting.
% The compiled dgeqrf_mex and apply_q_mex connectors must be on the path.

if nargin < 1, repeats = 5; end
if nargin < 2, makePlot = true; end
assert(isscalar(repeats) && isfinite(repeats) && repeats >= 1 && repeats == fix(repeats), ...
    'repeats must be a positive integer.');

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'solvers'),fullfile(root,'connectors'), ...
    fullfile(root,'fix_rank_functions'),fullfile(root,'supportingfunctions'));
assert(exist('dgeqrf_mex','file') == 3 && exist('apply_q_mex','file') == 3, ...
    'Build the MEX connectors by running generate_mex from the connectors folder.');

oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
trialSeeds = 2010+(0:repeats-1);

m = 20;
n = 30;
r = 6;

baseline = [2.5, 0.25, 0.5];
names = {'nu','sigma','tau'};
labels = {'$\nu$','$\sigma$','$\tau$'};
displayxTicks = {[2.1,2.3,2.5,3,3.5,4], [0.05,0.15,0.25,0.35,0.4,0.45], [0.1,0.3,0.5,0.7,0.8,0.9]};
grids = {[2.1,2.2,2.3,2.4,2.5,2.7,3,3.5,4], ...
         [0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45], ...
         [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]};
options = struct('tolKKTres',1e-10,'verbosity',0,'maxiter',300, ...
    'maxtime',Inf,'mineigval_correction',1e-5,'qo_gauss_newton_threshold',1e-4);

% Store the common default once and reuse its measurements in all panels.
settings = baseline;
rowsForPanel = cell(1,numel(names));
for j = 1:numel(names)
    changed = grids{j} ~= baseline(j);
    variants = repmat(baseline,nnz(changed),1);
    variants(:,j) = grids{j}(changed)';
    rowsForPanel{j} = ones(size(grids{j}));
    rowsForPanel{j}(changed) = size(settings,1)+(1:size(variants,1));
    settings = [settings; variants]; %#ok<AGROW>
end
numSettings = size(settings,1);
runOptions = repmat(options,numSettings,1);
for i = 1:numSettings
    runOptions(i).nu = settings(i,1);
    runOptions(i).sigma = settings(i,2);
    runOptions(i).tau = settings(i,3);
end

timedKkt = NaN(numSettings,repeats);
cpuSeconds = NaN(size(timedKkt));
converged = false(size(timedKkt));
budgetKkt = NaN(numSettings,repeats);
budgetIterations = zeros(numSettings,repeats);
lineSearchFailed = false(numSettings,repeats);
iterationBudget = options.maxiter;
instances = cell(1,repeats);

for trial = 1:repeats
    % All parameter settings are paired on the same random instance.
    rng(trialSeeds(trial),'twister');
    A = rand(m,r)*rand(r,n);
    numSampled = ceil(0.8*m*n);
    numObserved = ceil(numSampled/4);
    numEqualities = ceil(numObserved/4);
    indices = randperm(m*n,numSampled)';
    eqindices = indices(1:numEqualities);
    ineqindices = indices(numObserved+1:end);
    P = zeros(m,n);
    P(indices(numEqualities+1:numObserved)) = 1;
    [U,S,V] = svd(0.1*A,'econ');
    x0 = struct('U',U(:,1:r),'S',S(1:r,1:r),'V',V(:,1:r));
    X0 = x0.U*x0.S*x0.V';
    assert(rank(X0) == r && all(X0(ineqindices) > 0) && ...
        all(X0(eqindices) < A(eqindices)), 'The starting point must be strictly feasible.');

    instances{trial} = struct('seed',trialSeeds(trial),'A',A,'P',P, ...
        'eqindices',eqindices,'ineqindices',ineqindices,'x0',x0);

    % Warm up the MATLAB code and the MEX connectors before recording time.
    if trial == 1
        QP_free_rank2_mex(m,n,r,P,A,eqindices,ineqindices,x0,runOptions(1));
    end
    for i = randperm(numSettings)
        cpuStart = cputime;
        [~,~,timedKkt(i,trial),stop] = ...
            QP_free_rank2_mex(m,n,r,P,A,eqindices,ineqindices,x0,runOptions(i));
        cpuSeconds(i,trial) = cputime-cpuStart;
        converged(i,trial) = stop == 1;
        fprintf(['Timing (%d/%d): nu=%.2f sigma=%.2f tau=%.2f  ', ...
            'KKT=%.3e  CPU=%.4f s  reached=%d\n'], ...
            trial,repeats,settings(i,:),timedKkt(i,trial),cpuSeconds(i,trial),converged(i,trial));
    end

    % Measure the residual under the budget on the same instance.
    for i = 1:numSettings
        opts = runOptions(i);
        opts.tolKKTres = -Inf; % Disable the residual-based stop for this solve.
        [~,~,budgetKkt(i,trial),~,diagnostics] = ...
            QP_free_rank2_mex(m,n,r,P,A,eqindices,ineqindices,x0,opts);
        budgetIterations(i,trial) = diagnostics.iterations;
        lineSearchFailed(i,trial) = diagnostics.lineSearchFailed;
        fprintf(['Accuracy (%d/%d): nu=%.2f sigma=%.2f tau=%.2f  ', ...
            'KKT=%.3e  iter=%d  lineSearchFailed=%d\n'], ...
            trial,repeats,settings(i,:),budgetKkt(i,trial), ...
            budgetIterations(i,trial),lineSearchFailed(i,trial));
    end
end

meanBudgetKkt = mean(budgetKkt,2);
meanCpuSeconds = NaN(numSettings,1);
successfulTrials = sum(converged,2);
for i = 1:numSettings
    if successfulTrials(i) > 0
        meanCpuSeconds(i) = mean(cpuSeconds(i,converged(i,:)));
    end
    fprintf(['Mean: nu=%.2f sigma=%.2f tau=%.2f  ', ...
        'KKT=%.3e  CPU=%.4f s  reached=%d/%d\n'], ...
        settings(i,:),meanBudgetKkt(i),meanCpuSeconds(i),successfulTrials(i),repeats);
end

results = struct('parameterNames',{names},'grids',{grids}, ...
    'rowsForPanel',{rowsForPanel},'settings',settings,'baseline',baseline, ...
    'targetTolerance',options.tolKKTres,'trialSeeds',trialSeeds, ...
    'timedKkt',timedKkt,'cpuSeconds',cpuSeconds,'converged',converged, ...
    'meanCpuSeconds',meanCpuSeconds,'successfulTrials',successfulTrials, ...
    'iterationBudget',iterationBudget,'budgetKkt',budgetKkt, ...
    'meanBudgetKkt',meanBudgetKkt,'budgetIterations',budgetIterations, ...
    'lineSearchFailed',lineSearchFailed);
outputDir = fullfile(root,'results\results_fixedrank_sensitivity');
if ~exist(outputDir,'dir'), mkdir(outputDir); end
save(fullfile(outputDir,'fixedrank_parameter_sensitivity.mat'), ...
    'results','instances','options');
if ~makePlot, return; end

figureHandle = figure('Color','w','Position',[100 100 1230 405]);
layout = tiledlayout(figureHandle,1,3,'TileSpacing','compact','Padding','compact');
blue = [0 0.34 0.66];
orange = [0.77 0.28 0.10];
for j = 1:numel(names)
    ax = nexttile(layout);
    rows = rowsForPanel{j};
    yyaxis(ax,'left');
    plottedKkt = results.meanBudgetKkt(rows);
    plottedKkt(plottedKkt == 0) = realmin;
    hKkt = semilogy(ax,grids{j},plottedKkt, ...
        '-o','Color',blue,'LineWidth',1.4,'MarkerSize',5);
    ylabel(ax,sprintf('Mean KKT residual'));
    yyaxis(ax,'right');
    hCpu = plot(ax,grids{j},results.meanCpuSeconds(rows), ...
        '--s','Color',orange,'LineWidth',1.4,'MarkerSize',5);
    ylabel(ax,'Mean CPU time to $10^{-10}$ (s)','Interpreter','latex');
    xlabel(ax,labels{j},'Interpreter','latex');
    xticks(ax,displayxTicks{j});
    box(ax,'on');
    ax.YAxis(1).Color = blue;
    ax.YAxis(2).Color = orange;
    if j == 1
        key = legend(ax,[hKkt,hCpu],{'Mean KKT residual','Mean CPU time to tolerance'}, ...
            'Orientation','horizontal');
        key.Layout.Tile = 'north';
    end
end
exportgraphics(layout,fullfile(outputDir,'fixedrank_parameter_sensitivity.pdf'), ...
    'ContentType','vector');
end
