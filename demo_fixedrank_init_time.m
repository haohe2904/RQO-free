%% Paired comparison of starting-point costs for fixed-rank matrix completion
% Run this script directly. No benchmark solver runs after Phase I.
% .seconds(configuration, trial, method), .meanTime(configuration, method).
% Method 1 = REPM-LQH, method 2 = SN-MALM-I. Alternate order by trial.
% Both use the same generated starts and the same per-attempt time limit.
repeat = 20;
warmup = true;  % one unreported run before the first configuration
dims = [10 10 3; 10 10 4; 10 20 3; 10 20 4; ...
        20 20 6; 20 20 8; 20 40 6; 20 40 8];
assert(isscalar(repeat) && isfinite(repeat) && repeat >= 1 && repeat == fix(repeat));
rootDir = fileparts(mfilename('fullpath'));
for folder = {'clients','connectors','fix_rank_functions','manopt','solvers','supportingfunctions'}
    addpath(genpath(fullfile(rootDir,folder{1})));
end

% Same Phase I options and seeds as demo_fixedrank_rub.
options = struct();
options.phaseI = struct('maxOuterIter',200,'maxInnerIter',200,'maxtime',40, ...
    'tolKKTres',1e-2,'startingtolgradnorm',1,'endingtolgradnorm',1e-2,'outerverbosity',0);
fixedrankInit = struct();
fixedrankInit.dims = dims;
fixedrankInit.seeds = 88*(1:repeat)+100;
nConfig = size(dims,1);
fixedrankInit.methods = {'REPM-LQH','SN-MALM-I'};
fixedrankInit.seconds = nan(nConfig,repeat,2);
fixedrankInit.drawSeconds = nan(nConfig,repeat,2);
fixedrankInit.strict = false(nConfig,repeat,2);
fixedrankInit.meanTime = nan(nConfig,2);
fixedrankInit.stdTime = nan(nConfig,2);
fixedrankInit.strictCount = zeros(nConfig,2);
fixedrankInit.speedup = nan(nConfig,1);
fixedrankInit.attempts = zeros(nConfig,repeat,2);
fixedrankInit.failedChecks = zeros(nConfig,repeat,2);
fixedrankInit.usedSVD = false(nConfig,repeat,2);
fixedrankInit.svdCount = zeros(nConfig,2);
fixedrankInit.meanAttempts = nan(nConfig,2);
fprintf('\nMatrix completion | paired initialization only (seconds)\n');
fprintf('Speedup = mean REPM-LQH time / mean SN-MALM-I time. Strict counts final strict starts.\n');
fprintf('%14s %12s %5s %11s %11s %8s %6s %7s %9s\n', ...
    '(d,s,r)','Method','Runs','Mean','Std','Tries','SVD','Strict','Speedup');
for q = 1:nConfig
    d = dims(q,1); s = dims(q,2); r = dims(q,3);
    initManifold = fixedrankembeddedfactory(d,s,r);
    for i = (1-double(warmup && q == 1)):repeat
        % i=0 is only the optional warm-up. Reset both streams on every run.
        seed = 88*i+100;
        randn('state',double(seed));
        rand('state',double(seed));
        while true
            L = rand(d,r); R = rand(s,r);
            A = L*R';
            if rank(A) == r, break; end
        end
        numN = ceil(0.8*d*s);
        numJ = ceil(0.25*numN);
        indexN = randperm(d*s,numN);
        ineqindices = indexN(numJ+1:end)';
        P = zeros(d,s);
        P(indexN(1:numJ)) = 1;
        nonzeroidcs = find(P);
        stream = RandStream('mlfg6331_64');
        eqindices = sort(randsample(stream,nonzeroidcs,ceil(0.25*numJ)));
        P(eqindices) = 0;

        client = @(cfg) client_fixedrank_rub(d,s,r,P,A,eqindices,ineqindices,options,cfg);
        pair = time_init_pair(client,initManifold.rand,10,i);
        if i == 0, continue; end
        for j = 1:2
            stats = pair{j};
            fixedrankInit.seconds(q,i,j) = stats.seconds;
            fixedrankInit.drawSeconds(q,i,j) = stats.drawSeconds;
            fixedrankInit.strict(q,i,j) = stats.strict;
            fixedrankInit.attempts(q,i,j) = stats.attempts;
            fixedrankInit.failedChecks(q,i,j) = stats.failedChecks;
            fixedrankInit.usedSVD(q,i,j) = stats.usedSVD;
        end
    end
    for j = 1:2
        t = fixedrankInit.seconds(q,:,j);
        fixedrankInit.meanTime(q,j) = mean(t);
        fixedrankInit.stdTime(q,j) = std(t);
        fixedrankInit.strictCount(q,j) = nnz(fixedrankInit.strict(q,:,j));
        ratio = '-';
        if j == 2 && mean(t) > 0
            fixedrankInit.speedup(q) = fixedrankInit.meanTime(q,1)/mean(t);
            ratio = sprintf('%.2fx',fixedrankInit.speedup(q));
        end
        fixedrankInit.meanAttempts(q,j) = mean(fixedrankInit.attempts(q,:,j));
        fixedrankInit.svdCount(q,j) = nnz(fixedrankInit.usedSVD(q,:,j));
        fprintf('%14s %12s %5d %11.6f %11.6f %8.2f %6d %7d %9s\n', ...
            sprintf('(%d,%d,%d)',d,s,r),fixedrankInit.methods{j},repeat,mean(t),std(t), ...
            fixedrankInit.meanAttempts(q,j),fixedrankInit.svdCount(q,j),fixedrankInit.strictCount(q,j),ratio);
    end
end
fprintf('Tries = mean solver calls. SVD = runs using the fallback, included in Mean.\n');
fprintf('Raw times: fixedrankInit.seconds(:,:,1) for REPM-LQH, fixedrankInit.seconds(:,:,2) for SN-MALM-I.\n');
