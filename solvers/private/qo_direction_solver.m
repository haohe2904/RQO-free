function solve = qo_direction_solver(H, G, alpha, diagonal)
% Eliminate well-scaled multiplier rows, and reuse the remaining factor
% for the sequential QO-free right-hand sides.
d = size(H,1);
eliminate = abs(diagonal) >= 1e-3;
keep = ~eliminate;
fullL = [];
fullU = [];
fullP = [];
if ~any(eliminate)
    solve = @solveFull;
    return;
end

GE = G(:,eliminate);
GR = G(:,keep);
inverseDiagonal = 1./diagonal(eliminate);
alphaE = alpha(eliminate);
weights = alphaE.*inverseDiagonal;
reducedH = H - GE*spdiags(weights,0,numel(weights),numel(weights))*GE';
useCholesky = false;
if ~any(keep)
    [R,flag] = chol((reducedH+reducedH')/2);
    useCholesky = flag == 0;
end
if ~useCholesky
    reduced = [reducedH, full(GR); ...
        alpha(keep).*full(GR'), diag(diagonal(keep))];
    [reducedL,reducedU,reducedP] = lu(reduced,'vector');
end
solve = @solveReduced;

    function z = solveReduced(rhs)
        if ~isempty(fullL)
            z = solveFull(rhs);
            return;
        end
        b = rhs(d+1:end);
        bE = inverseDiagonal.*b(eliminate);
        reducedRhs = [rhs(1:d)-GE*bE; b(keep)];
        if useCholesky
            result = R\(R'\reducedRhs);
        else
            result = reducedU\(reducedL\reducedRhs(reducedP));
        end
        p = result(1:d);
        y = zeros(size(b));
        y(keep) = result(d+1:end);
        y(eliminate) = bE - weights.*(GE'*p);
        err = [H*p+G*y-rhs(1:d); alpha.*(G'*p)+diagonal.*y-b];
        if any(~isfinite(err)) || norm(err,inf) > 1e-10*max(1,norm(rhs,inf))
            z = solveFull(rhs);
        else
            z = [p;y];
        end
    end

    function z = solveFull(rhs)
        if isempty(fullL)
            [fullL,fullU,fullP] = lu([H, full(G); alpha.*full(G'), diag(diagonal)],'vector');
        end
        z = fullU\(fullL\rhs(fullP));
    end
end
