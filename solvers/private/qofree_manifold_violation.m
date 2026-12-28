function value = qofree_manifold_violation(x, name)
% Section 6.2 uses a column norm defect for Oblique and a rank indicator.
name = lower(name);
value = 0;
if contains(name,'oblique')
    value = norm(sum(x.^2,1)-1);
elseif contains(name,'rank')
    % U and V are orthonormal factors. Their product with S has the same
    % nonzero singular values, with the rank tolerance for the full matrix.
    if any(~isfinite(x.S(:))) || any(~isfinite(x.U(:))) || any(~isfinite(x.V(:)))
        value = Inf;
    else
        singularValues = svd(x.S);
        threshold = max(size(x.U,1),size(x.V,1))*eps(max(singularValues));
        if any(singularValues <= threshold), value = Inf; end
    end
elseif isstruct(x) && all(isfield(x,{'J','R','Q'}))
    % Use the stable-identification manifold defect from its benchmark.
    if any(~isfinite(x.J(:))) || any(~isfinite(x.R(:))) || any(~isfinite(x.Q(:)))
        value = Inf;
    else
        [~,rflag] = chol((x.R+x.R')/2);
        [~,qflag] = chol((x.Q+x.Q')/2);
        if rflag || qflag
            value = Inf;
        else
            value = norm(x.J+x.J','fro') + norm(x.R-x.R','fro') + norm(x.Q-x.Q','fro');
        end
    end
elseif contains(name,'stiefel') || contains(name,'grassmann')
    value = norm(x'*x-eye(size(x,2)),'fro');
elseif contains(name,'sphere')
    value = abs(sum(x(:).^2)-1);
end
end
