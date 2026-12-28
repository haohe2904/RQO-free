function G = qo_oblique_gradients(basis, d, s)
% The constraint gradients are block diagonal over the sphere columns.
rows = repmat((1:d-1)',d,1)+(0:s-1)*(d-1);
cols = kron((1:d)',ones(d-1,1))+(0:s-1)*d;
values = -reshape(permute(reshape(basis,d,d-1,s),[2,1,3]),[],1);
G = sparse(rows(:),cols(:),values,(d-1)*s,d*s);
end
