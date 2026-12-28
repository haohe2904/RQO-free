function results = demo_fixedrank_localfigure(seed,makePlot)
% Reproduce Figure 1 at (d,s,r) = (20,30,6) and report endpoint diagnostics.
% The iteration error is measured against the final computed iterate.
if nargin < 1, seed = 2005; end
if nargin < 2, makePlot = true; end

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'solvers'),fullfile(root,'connectors'), ...
    fullfile(root,'supportingfunctions'),fullfile(root,'fix_rank_functions'));
assert(exist('dgeqrf_mex','file') == 3 && exist('apply_q_mex','file') == 3, ...
    'Compile the QR MEX connectors for your MATLAB platform using connectors/generate_mex.m.');
oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
rng(seed,'twister');
m = 10; n = 15; r = 3;

% Use the sampling and strictly feasible initialization in the sensitivity demo.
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
    all(X0(eqindices) < A(eqindices)), 'The starting point must be strictly feasible and have rank r.');

options = struct('tolKKTres',1e-13,'verbosity',0,'maxiter',1000,'maxtime',300, ...
    'mineigval_correction',1e-5,'qo_gauss_newton_threshold',1e-4, ...
    'nu',2.3,'sigma',0.4,'tau',0.8,'record_iteration_history',true);
clock = tic;
[xfinal,~,kkt,stop,diagInfo] = QP_free_rank2_mex(m,n,r,P,A,eqindices,ineqindices,x0,options);
elapsed = toc(clock);
Xfinal = diagInfo.history.X(:,:,end);
kktHistory = diagInfo.history.KKT;
iterations = (0:diagInfo.iterations)';
difference = diagInfo.history.X-Xfinal;
errorHistory = sqrt(sum(reshape(difference.^2,m*n,[]),1))';
activityTolerance = 1e-8;
endpoint = qo_fixedrank_endpoint_diagnostics(xfinal,A,P,eqindices,ineqindices, ...
    diagInfo.inequalityMultipliers,diagInfo.equalityMultipliers,activityTolerance);

if stop == 1
    reason = 'KKT tolerance';
elseif diagInfo.lineSearchFailed
    reason = 'line search';
elseif diagInfo.iterations >= options.maxiter
    reason = 'iteration limit';
else
    reason = 'time limit';
end
fprintf('\nFigure 1 | RQO-free MEX | (d,s,r) = (%d,%d,%d) | seed %d\n',m,n,r,seed);
fprintf('Iterations: %d    Time: %.3f s    Stop: %s\n',diagInfo.iterations,elapsed,reason);
fprintf('Final KKT residual: %.6e (requested %.0e)\n',kkt,options.tolKKTres);
fprintf('Observed least-squares fit ||P.*(X-A)||_F: %.6e\n',endpoint.fitNorm);
fprintf('Equality residual: %.6e    Riemannian Lagrangian gradient: %.6e\n', ...
    endpoint.equalityResidual,endpoint.gradLagNorm);
fprintf('Minimum nonnegativity slack: %.6e    Activity tolerance: %.1e\n', ...
    endpoint.minInequalitySlack,endpoint.activityTolerance);
fprintf('Active inequalities: %d/%d\n',numel(endpoint.activeRows),endpoint.numInequalities);
if ~isempty(endpoint.activeRows)
    fprintf('  (row, column) = (%d, %d)\n',[endpoint.activeRows(:),endpoint.activeCols(:)]');
end
fprintf('Original multiplier norms (inequality, equality): %.6e, %.6e\n', ...
    endpoint.inequalityMultiplierNorm,endpoint.equalityMultiplierNorm);
fprintf('Tangent dimension: %d    Objective entries: %d    Equalities: %d\n', ...
    endpoint.tangentDimension,endpoint.numObjectiveEntries,endpoint.numEqualities);
fprintf('Active Jacobian rank: %d/%d    Smallest singular value: %.6e    Rank tolerance: %.1e\n', ...
    endpoint.licqRank,endpoint.licqRows,endpoint.minActiveJacobianSingularValue,endpoint.licqTolerance);
fprintf('Common tangent nullity of objective and equality sampling: %d\n', ...
    endpoint.observationEqualityNullity);
fprintf('Reduced original Riemannian Lagrangian Hessian dimension: %d\n', ...
    numel(endpoint.reducedSpectrum));
if ~isempty(endpoint.reducedSpectrum)
    fprintf('  Eigenvalue range: [%.6e, %.6e]\n', ...
        endpoint.reducedSpectrum(1),endpoint.reducedSpectrum(end));
end
fprintf('  Positive: %d    Near zero: %d    Negative: %d    Spectral tolerance: %.1e\n', ...
    endpoint.numPositive,endpoint.numNearZero,endpoint.numNegative,endpoint.eigenTolerance);
if ~endpoint.strictlyComplementary
    fprintf('  Weakly active inequalities require a critical-cone check to assess SOSC.\n');
end

results = struct('sizes',[m,n,r],'seed',seed,'options',options,'iterations',iterations, ...
    'finalKKT',kkt,'stopReason',reason,'kktHistory',kktHistory,'errorHistory',errorHistory, ...
    'endpoint',endpoint);
if makePlot
    drawFigure(iterations,kktHistory,errorHistory,root);
end
end

function drawFigure(iterations,kktHistory,errorHistory,root)
blue = [0 0.34 0.66];
orange = [0.77 0.28 0.10];
fig = figure('Color','w','Position',[100 100 1000 405]);
layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
ax(1) = nexttile(layout);
ax(2) = nexttile(layout);
series = {kktHistory,errorHistory};
colors = {blue,orange};
styles = {'-o','--s'};
for i = 1:2
    % Zero errors at the reference point cannot appear on a logarithmic axis.
    show = series{i} > 0 & isfinite(series{i});
    markers = unique(round(linspace(1,nnz(show),min(12,nnz(show)))));
    semilogy(ax(i),iterations(show),series{i}(show),styles{i}, ...
        'Color',colors{i},'LineWidth',1.4,'MarkerSize',5,'MarkerIndices',markers);
    xlabel(ax(i),'Iteration $k$','Interpreter','latex');
    box(ax(i),'on');
    ax(i).YAxis.Color = colors{i};
    xlim(ax(i),[0,max(1,iterations(end))]);
end
ylabel(ax(1),'KKT residual');
ylabel(ax(2),'$\|X^k-X_{\mathrm{final}}\|_{\mathrm F}$','Interpreter','latex');
outputDir = fullfile(root,'results\results_fixedrank_figure1');
if ~exist(outputDir,'dir'), mkdir(outputDir); end
exportgraphics(layout,fullfile(outputDir,'fixedrank_figure1_10x15x3.pdf'),'ContentType','vector');
print(fig,fullfile(outputDir,'fixedrank_figure1_10x15x3.eps'),'-depsc','-painters');
end
