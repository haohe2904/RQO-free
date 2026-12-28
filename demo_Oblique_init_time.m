%% Paired comparison of starting-point costs for nonnegative PCA on the oblique manifold
% Run this script directly. No benchmark solver runs after Phase I.
% .seconds(configuration, trial, method), .meanTime(configuration, method).
% Method 1 = REPM-LQH, method 2 = SN-MALM-I. Alternate order by trial.
% Both use the same generated starts and the same per-attempt time limit.
repeat = 20;  % match the 20-run PCA robustness experiment
warmup = true;  % one unreported run before the first configuration
dims = [50 20; 70 20; 90 20; 70 10; 70 30];
assert(isscalar(repeat) && isfinite(repeat) && repeat >= 1 && repeat == fix(repeat));
rootDir = fileparts(mfilename('fullpath'));
for folder = {'clients','connectors','fix_rank_functions','manopt','solvers','supportingfunctions'}
    addpath(genpath(fullfile(rootDir,folder{1})));
end

% Same Phase I options and seed sequence as demo_Oblique_rub.
Upsilon = 0.5;
options = struct('verbosity',0);
options.phaseI = struct('maxOuterIter',30,'maxInnerIter',200,'maxtime',30, ...
    'tolKKTres',1e-1,'startingtolgradnorm',100,'endingtolgradnorm',1e-1,'outerverbosity',0);
obliqueInit = struct();
obliqueInit.dims = dims;
obliqueInit.seeds = 111*(1:repeat)+1000;
nConfig = size(dims,1);
obliqueInit.methods = {'REPM-LQH','SN-MALM-I'};
obliqueInit.seconds = nan(nConfig,repeat,2);
obliqueInit.drawSeconds = nan(nConfig,repeat,2);
obliqueInit.strict = false(nConfig,repeat,2);
obliqueInit.meanTime = nan(nConfig,2);
obliqueInit.stdTime = nan(nConfig,2);
obliqueInit.strictCount = zeros(nConfig,2);
obliqueInit.speedup = nan(nConfig,1);
fprintf('\nNonnegative PCA | paired initialization only (seconds)\n');
fprintf('Speedup = mean REPM-LQH time / mean SN-MALM-I time. Strict counts final strict starts.\n');
fprintf('%14s %12s %5s %11s %11s %7s %9s\n', ...
    '(d,s)','Method','Runs','Mean','Std','Strict','Speedup');
for q = 1:nConfig
    d = dims(q,1); s = dims(q,2);
    initManifold = obliquefactory(d,s);
    for i = (1-double(warmup && q == 1)):repeat
        % i=0 is only the optional warm-up. Reset both streams on every run.
        seed = 111*i+1000;
        randn('state',double(seed));
        rand('state',double(seed));
        A = rand(d,s); C = -A*A';
        V = ones(s,1); V = V/norm(V,'fro');

        client = @(cfg) client_ob_rub(d,s,Upsilon,V,A,C,options,cfg);
        pair = time_init_pair(client,initManifold.rand,1,i);
        if i == 0, continue; end
        for j = 1:2
            stats = pair{j};
            obliqueInit.seconds(q,i,j) = stats.seconds;
            obliqueInit.drawSeconds(q,i,j) = stats.drawSeconds;
            obliqueInit.strict(q,i,j) = stats.strict;
        end
    end
    for j = 1:2
        t = obliqueInit.seconds(q,:,j);
        obliqueInit.meanTime(q,j) = mean(t);
        obliqueInit.stdTime(q,j) = std(t);
        obliqueInit.strictCount(q,j) = nnz(obliqueInit.strict(q,:,j));
        ratio = '-';
        if j == 2 && mean(t) > 0
            obliqueInit.speedup(q) = obliqueInit.meanTime(q,1)/mean(t);
            ratio = sprintf('%.2fx',obliqueInit.speedup(q));
        end
        fprintf('%14s %12s %5d %11.6f %11.6f %7d %9s\n', ...
            sprintf('(%d,%d)',d,s),obliqueInit.methods{j},repeat,mean(t),std(t), ...
            obliqueInit.strictCount(q,j),ratio);
    end
end
fprintf('Mean includes random start, Phase I and entrywise absolute value.\n');
fprintf('Raw times: obliqueInit.seconds(:,:,1) for REPM-LQH, obliqueInit.seconds(:,:,2) for SN-MALM-I.\n');
