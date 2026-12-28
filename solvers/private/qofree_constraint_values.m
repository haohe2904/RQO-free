function [c,h] = qofree_constraint_values(problem, x, condet)
c = zeros(0,1);
h = zeros(0,1);
if condet.has_ineq_cost
    c = cellfun(@(f) f(x),problem.ineq_constraint_cost(:));
end
if condet.has_eq_cost
    h = cellfun(@(f) f(x),problem.eq_constraint_cost(:));
end
end
