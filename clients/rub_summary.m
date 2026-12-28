function summary = rub_summary(label, methods, tolerances, firstTime)
% firstTime(method, target, run) is in seconds, NaN for missed targets.
n = size(firstTime,3);
assert(n > 0 && size(firstTime,1) == numel(methods) && ...
    size(firstTime,2) == numel(tolerances), 'Unexpected robustness dimensions.');
summary.label = label;
summary.methods = methods;
summary.tolerances = tolerances;
summary.firstTime = firstTime;
summary.numSuccess = sum(isfinite(firstTime),3);
summary.rate = summary.numSuccess / n;
summary.meanTime = nan(size(summary.rate));
fprintf('\n%s | %d runs\n',label,n);
for j = 1:numel(tolerances)
    fprintf('KKT residual <= %.2g\n',tolerances(j));
    fprintf('%-16s %12s %14s %16s\n','Method','Num_success','Rate_success','Ave_time (s)');
    for k = 1:numel(methods)
        t = firstTime(k,j,:);
        t = t(isfinite(t));
        displayTime = '-';
        if ~isempty(t)
            summary.meanTime(k,j) = mean(t(:));
            displayTime = sprintf('%.6f',summary.meanTime(k,j));
        end
        fprintf('%-16s %12d %14.4f %16s\n',methods{k}, ...
            summary.numSuccess(k,j),summary.rate(k,j),displayTime);
    end
end
fprintf('%s\n',repmat('*',1,64));
end
