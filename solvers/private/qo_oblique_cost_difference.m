function val = qo_oblique_cost_difference(X, trial, A, egrad, weight)
% Evaluate the objective difference using the unit-norm column identities.
D = trial-X;
radial = sum(X.*egrad,1);
grad = egrad-X.*radial;
mapped = D'*A;
columnSum = sum(D,2);
val = sum(grad(:).*D(:)) - 0.5*sum(radial.*sum(D.^2,1)) ...
    - sum(mapped(:).^2) + weight*(columnSum'*columnSum);
end
