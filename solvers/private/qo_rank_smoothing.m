function [alpha,beta,delta] = qo_rank_smoothing(c,gamma)
% Evaluate the smoothing coefficients without subtracting nearly equal terms.
q = hypot(c,gamma);
alpha = 1+c./q;
negative = c < 0;
alpha(negative) = (gamma(negative)./q(negative)).* ...
    (gamma(negative)./(q(negative)-c(negative)));
delta = 1./sqrt(q.*(gamma+q));
beta = abs(c).*delta;
end
