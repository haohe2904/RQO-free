function H = qo_rank_hessian(x, Uperp, Vperp, gradient, obsRows, obsCols, obsWeights)
% The sampled objective contributes a weighted Gram matrix of entry
% gradients. The curvature couples only the two complementary blocks.
[m,k] = size(x.U);
n = size(x.V,1);
dim = k*(m+n-k);
H = zeros(dim);
blockSize = max(1,floor(2e6/dim));
for first = 1:blockSize:numel(obsWeights)
    batch = first:min(first+blockSize-1,numel(obsWeights));
    J = qo_rank_entry_gradients(x.U,x.V,Uperp,Vperp,obsRows(batch),obsCols(batch));
    weights = obsWeights(batch);
    if all(weights == 1)
        H = H + J*J';
    else
        H = H + (J.*reshape(weights,1,[]))*J';
    end
end
if isempty(gradient), return; end  % Gauss-Newton uses the Gram matrix only.
curvature = kron(diag(x.invS),Uperp'*gradient*Vperp);
up = k^2+1:m*k;
vp = m*k+1:dim;
H(up,vp) = H(up,vp)+curvature;
H(vp,up) = H(vp,up)+curvature';
end
