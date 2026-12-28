function direction = qo_second_order_correction(H, A, b)
% Compute the minimum H-norm correction by thin QR, or return zero.
direction = zeros(size(H,1),1);
if isempty(b) || size(A,1) > size(A,2) || ...
        any(~isfinite(b)) || any(~isfinite(H(:)))
    return;
end

[R, flag] = chol(H);
if flag ~= 0
    return;
end

scaledConstraints = full(A)/R;
if any(~isfinite(scaledConstraints(:)))
    return;
end
[Q, T] = qr(scaledConstraints',0);
if ~(rcond(T) > sqrt(eps))
    return;
end

candidate = R\(Q*(T'\b));
if any(~isfinite(candidate))
    return;
end
if norm(A*candidate-b) <= 1e-10*max(1,norm(b))
    direction = candidate;
end
end
