function results = demo_fixedrank_retraction_domain()
% Check the truncated-SVD retraction domain in 20 fixed-rank RQO-free runs.
% Run from the Code_OP_free directory with compiled QR MEX connectors.

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'solvers'),fullfile(root,'connectors'), ...
    fullfile(root,'fix_rank_functions'),fullfile(root,'supportingfunctions'));
assert(exist('dgeqrf_mex','file') == 3 && exist('apply_q_mex','file') == 3, ...
    'Compile dgeqrf_mex and apply_q_mex for your MATLAB platform (see connectors/generate_mex.m).');

oldRng = rng;
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
sizes = [10,20,3; 10,20,4; 20,40,6; 20,40,8];
numRuns = 5;
seeds = reshape(2025+(0:numRuns*size(sizes,1)-1),numRuns,[])';
options = struct('tolKKTres',1e-10,'verbosity',0,'maxiter',2500,'maxtime',300, ...
    'mineigval_correction',1e-5,'qo_gauss_newton_threshold',1e-4, ...
    'nu',2.3,'sigma',0.4,'tau',0.8,'record_retraction_domain',true);

fprintf('Fixed-rank retraction-domain audit using QP_free_rank2_mex\n');
fprintf('KKT tolerance %.0e, at most %d iterations and %g seconds per run\n', ...
    options.tolKKTres,options.maxiter,options.maxtime);
for j = 1:size(sizes,1)
    m = sizes(j,1); n = sizes(j,2); r = sizes(j,3);
    fprintf('\n(d,s,r) = (%d,%d,%d), %d random instances\n',m,n,r,numRuns);
    fprintf('Each retraction column shows count/minimum gap.\n');
    fprintf('%4s %5s %5s %10s %15s %15s %15s %11s %11s  %s\n', ...
        'Run','Seed','Iter','Final KKT','Correction','Arc unit','Arc reduced', ...
        'Min sigma_r','Max F-norm','Stop');
    for trial = 1:numRuns
        seed = seeds(j,trial);
        rng(seed,'twister');
        [P,A,eqindices,ineqindices,x0] = makeInstance(m,n,r);
        [~,~,kkt,stop,diag] = QP_free_rank2_mex(m,n,r,P,A,eqindices,ineqindices,x0,options);
        run = diag.retractionDomain;
        run.seed = seed;
        run.iterations = diag.iterations;
        run.kktResidual = kkt;
        run.reachedTolerance = stop == 1;
        run.lineSearchFailed = diag.lineSearchFailed;
        runs(j,trial) = run; %#ok<AGROW>

        if run.reachedTolerance
            status = 'KKT tolerance';
        elseif run.lineSearchFailed
            status = 'line search';
        elseif run.iterations >= options.maxiter
            status = 'iteration limit';
        else
            status = 'time limit';
        end
        labels = cell(1,3);
        for i = 1:3
            labels{i} = sprintf('%d/%s',run.counts(i),formatGap(run.minGap(i)));
        end
        fprintf('%4d %5d %5d %10.3e %15s %15s %15s %11.3e %11.3e  %s\n', ...
            trial,seed,run.iterations,kkt,labels{:},run.minIterateSingularValue, ...
            run.maxIterateFrobeniusNorm,status);
    end
    bySize(j) = printSummary(sprintf('Summary (%d,%d,%d)',m,n,r),runs(j,:)); %#ok<AGROW>
end

results = struct('sizes',sizes,'options',options,'runs',runs,'bySize',bySize, ...
    'overall',printSummary('Overall summary',runs(:)));
end

function [P,A,eqindices,ineqindices,x0] = makeInstance(m,n,r)
% Use the same sampling and strictly feasible start as the sensitivity demo.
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
    all(X0(eqindices) < A(eqindices)), 'The starting point must have rank r and be strictly feasible.');
end

function summary = printSummary(title,runs)
summary = struct('numRuns',numel(runs),'counts',sum(vertcat(runs.counts),1), ...
    'minGap',min(vertcat(runs.minGap),[],1),'violations',sum(vertcat(runs.violations),1), ...
    'numIterates',numel(runs)+sum([runs.acceptedSteps]), ...
    'minIterateSingularValue',min([runs.minIterateSingularValue]), ...
    'maxIterateFrobeniusNorm',max([runs.maxIterateFrobeniusNorm]), ...
    'numReachedTolerance',nnz([runs.reachedTolerance]));
labels = {'Correction full steps','Arc-search unit steps','Arc-search reduced steps'};
fprintf('\n%s\n',title);
fprintf('  Runs: %d, KKT tolerance reached: %d/%d\n', ...
    summary.numRuns,summary.numReachedTolerance,summary.numRuns);
fprintf('  Retraction evaluations: %d\n',sum(summary.counts));
fprintf('  %-25s %8s %15s %11s\n','Evaluation type','Count','Min gap','Violations');
for i = 1:numel(labels)
    fprintf('  %-25s %8d %15s %11d\n',labels{i},summary.counts(i), ...
        formatGap(summary.minGap(i)),summary.violations(i));
end
fprintf('  Initial and accepted iterates checked: %d\n',summary.numIterates);
fprintf('  Min sigma_r(X^k): %.6e\n',summary.minIterateSingularValue);
fprintf('  Max ||X^k||_F:    %.6e\n',summary.maxIterateFrobeniusNorm);
end

function label = formatGap(gap)
if isfinite(gap)
    label = sprintf('%.6e',gap);
else
    label = 'n/a';
end
end
