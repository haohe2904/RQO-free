function results = demo_stable_iterate_bounds()
% Check the accepted RQO-free iterates for the 20 published starting points.
% Z in the manuscript is stored as R in the stable identification code.

root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'clients'));
options = stable_identification_options('StableIdentification');
options.maxiter = 1000;
options.maxtime = 240;
options.tolKKTres = 1e-8;
options.verbosity = 0;
options.mineigval_correction = 1e-5;
startLabels = 'abcdefghijklmnopqrst';

fprintf('Stable system identification: bounds on the RQO-free iterates\n');
fprintf('Published starting points a--t, tolerance %.0e, %d iterations and %g s per run\n', ...
    options.tolKKTres,options.maxiter,options.maxtime);
fprintf('%5s %5s %7s %11s %11s %11s %11s %11s %11s %11s  %s\n', ...
    'Start','Iter','Points','Final KKT','Max ||J||F','Max ||Z||F', ...
    'Max ||Q||F','Max ||x||F','Min eig(Z)','Min eig(Q)','Stop');
for j = 1:numel(startLabels)
    label = startLabels(j);
    [problem,x0] = stable_identification_problem(label,false);
    [~,~,residual,run] = QP_free_StableIdentification(problem,x0,options);
    run.startLabel = label;
    run.finalKKT = residual;
    run.reachedTolerance = residual <= options.tolKKTres;
    runs(j) = run; %#ok<AGROW>
    fprintf('%5c %5d %7d %11.3e %11.3e %11.3e %11.3e %11.3e %11.3e %11.3e  %s\n', ...
        label,run.iterations,run.numIterates,residual,run.maxFrobeniusNorms, ...
        run.minEigenvalues,run.stopReason);
end

overall = struct('numRuns',numel(runs),'numReachedTolerance',nnz([runs.reachedTolerance]), ...
    'numIterates',sum([runs.numIterates]), ...
    'maxFrobeniusNorms',max(vertcat(runs.maxFrobeniusNorms),[],1), ...
    'minEigenvalues',min(vertcat(runs.minEigenvalues),[],1));
results = struct('options',options,'runs',runs,'overall',overall);
fprintf('\nOverall summary\n');
fprintf('  Runs: %d, KKT tolerance reached: %d/%d\n', ...
    overall.numRuns,overall.numReachedTolerance,overall.numRuns);
fprintf('  Initial and accepted iterates checked: %d\n',overall.numIterates);
fprintf('  Max ||J^k||_F:         %.6e\n',overall.maxFrobeniusNorms(1));
fprintf('  Max ||Z^k||_F:         %.6e\n',overall.maxFrobeniusNorms(2));
fprintf('  Max ||Q^k||_F:         %.6e\n',overall.maxFrobeniusNorms(3));
fprintf('  Max product norm:     %.6e\n',overall.maxFrobeniusNorms(4));
fprintf('  Min lambda_min(Z^k):  %.6e\n',overall.minEigenvalues(1));
fprintf('  Min lambda_min(Q^k):  %.6e\n',overall.minEigenvalues(2));
end
