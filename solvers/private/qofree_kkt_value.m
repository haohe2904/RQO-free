function value = qofree_kkt_value(gradnorm, c, lambda, h, manifoldViolation)
% KKT residual in Section 6.2 of the RQO-free paper, for c <= 0 and h = 0.
c = c(:);
lambda = lambda(:);
terms = [gradnorm; min(lambda,0); max(c,0); lambda.*c; h(:)];
if any(~isfinite(terms))
    value = Inf;
else
    value = norm(terms) + manifoldViolation;
end
end
