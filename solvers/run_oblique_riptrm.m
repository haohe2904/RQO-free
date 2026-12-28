function out = run_oblique_riptrm(problem, x0, options)
% Vectorized derivatives of the entrywise constraints in the Oblique demos.
%fprintf('Starting RIPTRM-tCG\n');
problem.g = @(x) x(:);
problem.dg = @(x,p) p(:);
problem.gegrad = @(x,w) reshape(w, size(x));
zero = zeros(size(x0));
problem.gehess = @(x,w,p) zero;
% Absolute-value initialization can contain exact zeros. A zero slack
% disqualifies that common starting point for this method.
if any(~isfinite(x0(:)) | x0(:) <= 0)
    fprintf('RIPTRM-tCG stop: the common initial point is not strictly feasible.\n');
    out = struct('cost', NaN, 'residual', Inf, 'time', 0, 'success', false);
    return;
end
[~, cost, residual, info, success] = run_qofree_riptrm(problem, x0, options);
out = struct('cost', cost, 'residual', residual, 'time', info(end).time, 'success', success);
end
