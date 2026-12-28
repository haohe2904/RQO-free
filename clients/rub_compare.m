function data = rub_compare(problem, x0, options, solveQPFree, varargin)
% Shared fixed-rank and oblique robustness runner. The fixed-rank client
% also supplies A and the two index sets to RIPM and ALMSSN.
names = {'QP_free','SQP','ALM','LQH','LSE','RIPM','ALMSSN-LS-I','ALMSSN-LS-II'};
fields = {'QPfree','SQP','ALM','LQH','LSE','RIPM','ALMSSN_LSI','ALMSSN_LSII'};
% names = {'QP_free','ALMSSN-LS-I','ALMSSN-LS-II'};
% fields = {'QPfree','ALMSSN_LSI','ALMSSN_LSII'};
if isempty(varargin)
    names{end+1} = 'RIPTRM-tCG';
    fields{end+1} = 'RIPTRM';
end
targets = options.tolKKTres;
if isfield(options,'rubTolerances'), targets = options.rubTolerances; end
[options.tolKKTres, strict] = min(targets);
data.methods = names;
data.tolerances = targets;
data.firstTime = nan(numel(names),numel(targets));
data.error = cell(numel(names),1);
for k = 1:numel(names)
    opts = options;
    if any(strcmp(fields{k},{'ALMSSN_LSI','ALMSSN_LSII'}))
        opts.almssn.variants = 1 + strcmp(fields{k},'ALMSSN_LSII');
    end
    [observe, readTimes] = rub_timer(targets,options.maxtime);
    opts.rubRecord = observe;
    try
        switch fields{k}
            case 'QPfree'
                solveQPFree(opts);
            case 'SQP'
                SQP(problem,x0,opts);
            case 'ALM'
                almbddmultiplier(problem,x0,opts);
            case 'LQH'
                exactpenaltyViaSmoothinglqh(problem,x0,opts);
            case 'LSE'
                exactpenaltyViaSmoothinglse(problem,x0,opts);
            case 'RIPM'
                run_qofree_ripm(problem,x0,opts,varargin{:});
            case {'ALMSSN_LSI','ALMSSN_LSII'}
                run_qofree_almssn(problem,x0,opts,varargin{:});
            case 'RIPTRM'
                run_oblique_riptrm(problem,x0,opts);
        end
    catch err
        if ~isfield(options,'rubTolerances'), rethrow(err); end
        data.error{k} = err.message;
        warning('QOfree:RubSolver','%s stopped: %s',names{k},err.message);
    end
    data.firstTime(k,:) = readTimes();
    % Retain the original scalar fields for the strictest target.
    t = data.firstTime(k,strict);
    data.(fields{k}) = double(isfinite(t));
    if ~isfinite(t), t = 0; end
    data.([fields{k} '_time']) = t;
end
end
