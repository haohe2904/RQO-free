%%
%-------------------------- Fixed rank with nonnegativity and equality ----
%-------------------------- Measurement of Robustness -----------------------
% This code comes from Obara et al. https://github.com/shirokumakur0/Sequential-quadratic-programming-on-manifold.
% We made some minor changes.
close all; clear all; clc;

restoredefaultpath;
addpath(genpath('clients'));
addpath(genpath('connectors'));
addpath(genpath('fix_rank_functions'));
addpath(genpath('manopt'));
addpath(genpath('solvers'));
addpath(genpath('supportingfunctions'));

% Report every target from the same trajectory; stop at the smallest.
kktTargets = [1e-7, 1e-10];

%% Experiment
options.maxOuterIter = 5000;  % ALM, LQH, LSE, ALMSSN
options.maxiter = 2500;  % QO-free, SQP, RIPM, RIPTRM-tCG
options.maxInnerIter = 200;  % ALM, LQH, LSE and the SQP quadratic subproblem
options.maxtime = 600;  % seconds per solver run
options.rubTolerances = kktTargets;
options.tolKKTres = min(kktTargets);
rubResults = struct([]);
options.verbosity = 0;  % 0 silent, 1 every 100, 2 every iteration, 3 by residual decade
options.outerverbosity = options.verbosity;
options.startingtolgradnorm = max(1e-3, 1e3*options.tolKKTres);
options.endingtolgradnorm = 1e-16;  % ALM, LQH, LSE
options.mineigval_correction = 1e-5;
options.qo_gauss_newton_threshold = 1e-4;  % Exact Hessian at or below this KKT residual.

% Inner iteration budgets
options.almssn.maxCGIter = 300;
options.almssn.maxFirstOrderIter = 300;
options.almssn.maxNewtonIter = 10;

% RIPM Newton equation
options.KrylovIterMethod = true;
options.KrylovMaxiter = 1000;
options.KrylovTolrelres = 1e-9;

% Global RIPM (Algorithm 5): initial centrality and line search.
ripmBaseline = struct('heuristic_z_s', false, 'gamma', 0.9, ...
    'ls_beta', 1e-4, 'ls_theta', 0.5);
ripmWideRank8 = struct('heuristic_z_s', true, 'important', 0.3, ...
    'desired_tau_1', 0.01, 'gamma', 0.75, 'ls_beta', 0.01, 'ls_theta', 0.6);
% options.ripm.checkNTequation = true;

% LQH Phase I, used for setting.initialpoint = 'feasible_region'
options.phaseI.maxOuterIter = 200;
options.phaseI.maxInnerIter = 200;
options.phaseI.maxtime = 40;  % seconds per feasibility solve
options.phaseI.tolKKTres = 1e-2;
options.phaseI.startingtolgradnorm = 1;
options.phaseI.endingtolgradnorm = options.phaseI.tolKKTres;
options.phaseI.outerverbosity = min(options.verbosity, 1);

for rdim = [10, 20]
    for cdim = [rdim 2*rdim]
        for rankval = [0.3*rdim, 0.4*rdim]
            options.ripm = ripmBaseline;
            if rdim == 20 && cdim == 40 && rankval == 8
                options.ripm = ripmWideRank8;
            end
            eqconstratio = 0.25;  % [0.5]
            maskratio = 0.25;  % [0.5]
            %_______Set up data______
            repeat = 20;
            firstTime = [];
            for i = 1:repeat
                
                randstate = 88*i+100;%
                randn('state',double(randstate));
                rand('state',double(randstate));

                %______Set Object matrix_____
                % Generate a random mxn matrix A of rank k
                while true
                    L = rand(rdim, rankval);
                    R = rand(cdim, rankval);
                    A =  L*R';
                    rankA = rank(A);
                    if rankA == rankval
                        break
                    end
                end
                % Generate a random mask for observed entries: P(i, j) = 1 if the entry
                % (i, j) of A is observed, and 0 otherwise.
                initP = zeros(rdim, cdim);
                num_N = ceil(0.8*rdim*cdim); num_J = ceil(0.25*num_N);
                index_N = randperm(rdim*cdim, num_N);
                index_J = index_N(1:num_J);
                ineqindices = index_N(num_J+1:end)';
                for obs = index_J
                    initP(obs) = 1;
                end
                
                %%% For nonnegativity inequality and equality
                nonzero_num = nnz(initP);
                eqnum = ceil(nonzero_num * eqconstratio);
                nonzeroidcs = find(initP);
                s = RandStream('mlfg6331_64');
                eqindices = sort(randsample(s,nonzeroidcs,eqnum));
                for eqindex = eqindices'
                    initP(eqindex) = 0;
                end
                P = initP;
                
                %________for initial point_____
                setting.initialpoint =  'feasible_region';  % other cndidates: 'eye', 'random'
                
                %________Setting________
                setting.repeat = repeat;
                setting.row_dim = rdim;
                setting.col_dim = cdim;
                setting.rank = rankval;
                setting.mineigval_correction = options.mineigval_correction;
                setting.tolKKTres = -log10(options.tolKKTres);
                setting.maxOuterIter = options.maxOuterIter;
                setting.maxtime = options.maxtime;
                setting.verbosity = options.verbosity;
                setting.eqconstratio = eqconstratio;
                setting.maskratio = maskratio;
                setting.filepath = sprintf('nrep%dRowdim%dColdim%dRank%dTol%dEqratio%0.1eMaskratio%0.1e',...
                    setting.repeat, setting.row_dim, setting.col_dim, setting.rank, setting.tolKKTres,setting.eqconstratio, setting.maskratio);
                setting.P = P;
                setting.A = A;
                
                
                result = client_fixedrank_rub(rdim, cdim, rankval, P, A, eqindices, ineqindices, options, setting);
                
                if i == 1
                    firstTime = nan(numel(result.methods),numel(kktTargets),repeat);
                end
                firstTime(:,:,i) = result.firstTime;
            end
            label = sprintf('rdim: %d, cdim: %d, rank: %d',rdim,cdim,rankval);
            currentSummary = rub_summary(label,result.methods,kktTargets,firstTime);
            if isempty(rubResults)
                rubResults = currentSummary;
            else
                rubResults(end+1) = currentSummary;
            end
        end
    end
end
