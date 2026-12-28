function [H, lowerBound] = qo_oblique_hessian(basis, C, X, gradient, coupling, costFactor, shift)
% The sphere bases produce the column coupling and tangent curvature blocks.
[d,s] = size(X);
H = coupling*(basis'*basis);
radial = zeros(1,s);
if ~isempty(gradient)
    radial = sum(X.*gradient,1);
end
if nargin < 7, shift = 0; end
useFactor = nargin >= 6 && ~isempty(costFactor);
lowerBound = -Inf;
if useFactor
    if coupling >= 0, lowerBound = Inf; end
    % C = -costFactor*costFactor': project the thin factor once.
    projected = costFactor'*basis;
end
Id = eye(d-1);
for j = 1:s
    block = (j-1)*(d-1)+(1:d-1);
    if useFactor
        Z = projected(:,block);
        curvature = -2*(Z'*Z);
        % The column-coupling term is positive semidefinite.
        lowerBound = min(lowerBound,shift-radial(j)-2*sum(Z(:).^2));
    else
        Bj = basis(:,block);
        curvature = Bj'*(2*C*Bj);
    end
    H(block,block) = H(block,block) + curvature + (shift-radial(j))*Id;
end
end
