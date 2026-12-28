function result = client_stable_identification(benchmark, labels, options, regenerate)
% Common benchmark, starting point, residual tolerance and time limit.
% First index of result.(cost|residual|time|success) is the method.
if nargin < 4, regenerate = false; end
isStable = strcmp(benchmark, 'StableIdentification');
switch benchmark
    case 'StableIdentification'
        phaseOptions = struct();
        if isfield(options, 'phaseI'), phaseOptions = options.phaseI; end
        loadProblem = @(label) stable_identification_problem(label, regenerate, phaseOptions);
    case 'Rosenbrock'
        loadProblem = @(label) rosenbrock_riptrm_problem();
        labels = 'a'; % Appendix F specifies this single starting point.
        regenerate = false;
    otherwise
        error('Unknown benchmark: %s', benchmark);
end
methods = {'QP_free','SQP','ALM','LQH','LSE','RIPM','RIPTRM-tCG'};
%methods = {'QP_free'};
ssnNames = {'ALMSSN-LS-I','ALMSSN-LS-II'};
if isStable
    methods = [methods, ssnNames];
end
m = numel(methods);
n = numel(labels);
track = isfield(options,'rubTolerances');
if track
    result.tolerances = options.rubTolerances;
    options.tolKKTres = min(result.tolerances);
    result.firstTime = nan(m,numel(result.tolerances),n);
end
result.methods = methods;
result.labels = labels;
result.benchmark = benchmark;
result.riptrm_info = cell(1,n);
result.cost = NaN(m,n);
result.residual = Inf(m,n);
result.time = NaN(m,n);
result.success = false(m,n);
result.error = cell(m,n);
result.initial_min_slack = zeros(1,n);
result.initial_cost = zeros(1,n);
problems = cell(1,n);
starts = cell(1,n);
duals = cell(1,n);
for i = 1:n
    [problems{i}, starts{i}, duals{i}] = loadProblem(labels(i));
end
for i = 1:n
    problem = problems{i};
    x0 = starts{i};
    y0 = duals{i};
    result.initial_min_slack(i) = min(problem.g(x0));
    result.initial_cost(i) = problem.cost(x0);
    if regenerate
        fprintf('\n%s, Phase I start %d, min slack %.4e\n', ...
            benchmark, i, result.initial_min_slack(i));
    else
        fprintf('\n%s, start %s, min slack %.4e\n', ...
            benchmark, labels(i), result.initial_min_slack(i));
    end
    for k = 1:m
        methodOptions = options;
        if isStable && isfield(options,'stableBaselines') && ...
                isfield(options.stableBaselines,methods{k})
            methodOptions = mergeOptions(options, options.stableBaselines.(methods{k}));
        end
        if ~any(strcmp(methods{k},ssnNames))
            fprintf('Starting %s\n', methods{k});
        end
        if track
            [observe,readTimes] = rub_timer(result.tolerances,options.maxtime);
            methodOptions.rubRecord = observe;
        end
        clock = tic;
        try
            switch methods{k}
                case 'QP_free'
                    qopts = methodOptions;
                    if isfield(options, 'qo_mineigval_correction')
                        qopts.mineigval_correction = options.qo_mineigval_correction;
                    end
                    [x, ~, residual] = QP_free_StableIdentification(problem, x0, qopts);
                case 'SQP'
                    if isStable && isfield(methodOptions,'initialMultiplier') && ...
                            ~isfield(methodOptions,'mus')
                        methodOptions.mus = methodOptions.initialMultiplier*ones(size(y0));
                    end
                    [x, ~, residual] = SQP(problem, x0, methodOptions);
                case 'ALM'
                    almproblem = problem;
                    if isStable
                        % Liu and Boumal's experiments use Riemannian L-BFGS.
                        methodOptions.almInnerSolver = @rlbfgs;
                        if isfield(methodOptions,'initialMultiplier') && ...
                                ~isfield(methodOptions,'lambdas')
                            methodOptions.lambdas = methodOptions.initialMultiplier*ones(size(y0));
                        end
                        valid = problem.valid;
                        almproblem.valid = @(z) valid(z) && rcond(z.R) > eps && rcond(z.Q) > eps;
                    else
                        % Keep Obara et al.'s subsolver for the other benchmark.
                        methodOptions.almInnerSolver = @steepestdescent;
                    end
                    [x, ~, residual] = almbddmultiplier(almproblem, x0, methodOptions);
                case 'LQH'
                    [x, ~, residual] = exactpenaltyViaSmoothinglqh(problem, x0, methodOptions);
                case 'LSE'
                    [x, ~, residual] = exactpenaltyViaSmoothinglse(problem, x0, methodOptions);
                case 'RIPM'
                    [x, ~, residual] = run_qofree_ripm(problem, x0, methodOptions);
                case ssnNames
                    ssnopts = methodOptions;
                    if ~isfield(ssnopts, 'almssn'), ssnopts.almssn = struct(); end
                    ssnopts.almssn.variants = find(strcmp(methods{k},ssnNames));
                    run = run_qofree_almssn(problem,x0,ssnopts);
                    x = run.x;
                    residual = run.residual;
                case 'RIPTRM-tCG'
                    [x, ~, residual, info] = run_qofree_riptrm(problem, x0, methodOptions, y0);
                    result.riptrm_info{i} = info;
            end
        catch err
            result.time(k,i) = toc(clock);
            if track, result.firstTime(k,:,i) = readTimes(); end
            result.error{k,i} = err.message;
            warning('RIPTRMBenchmark:Solver', '%s failed at start %s: %s', ...
                methods{k}, labels(i), err.message);
            continue;
        end
        result.time(k,i) = toc(clock);
        if track, result.firstTime(k,:,i) = readTimes(); end
        result.cost(k,i) = problem.cost(x);
        result.residual(k,i) = residual;
        result.success(k,i) = isfinite(residual) && residual <= options.tolKKTres;
    end
end
end
