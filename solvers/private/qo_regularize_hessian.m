function H = qo_regularize_hessian(H, replacement, useGaussNewton, lowerBound)
% Apply the same eigenvalue threshold as the original QO-free method.
cutoff = 1e-5;
H = (H+H')/2;
diagonal = 1:size(H,1)+1:numel(H);
if nargin > 2 && useGaussNewton
    H(diagonal) = H(diagonal)+replacement;
    return;
end
if nargin > 3 && lowerBound > cutoff && ...
        lowerBound-cutoff > 64*eps(norm(H,'inf'))
    return;
end
shifted = H;
shifted(diagonal) = shifted(diagonal)-cutoff;
[~,flag] = chol(shifted);
if flag == 0
    return;
end
[V,D] = eig(H);
eigenvalues = diag(D);
adjust = eigenvalues < cutoff;
V = V(:,adjust);
H = H + (V.*(replacement-eigenvalues(adjust))')*V';
H = (H+H')/2;
end
