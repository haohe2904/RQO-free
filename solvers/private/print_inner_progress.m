function [last, decade] = print_inner_progress(stats, verbosity, last, decade, final)
% Report cumulative optimization subiterations on the selected outer rows.
if stats.iter == 0, return; end
currentDecade = floor(log10(stats.KKT_residual));
show = verbosity == 2 || (verbosity >= 3 && (last < 0 || currentDecade < decade)) ...
    || (verbosity == 1 && (stats.iter == 1 || mod(stats.iter,100) == 0));
if verbosity > 0 && stats.iter ~= last && (show || final)
    fprintf('Iter: %d, Subiter: %d, KKT Residual: %.4e, Time: %.4e\n', ...
        stats.iter,stats.subiter,stats.KKT_residual,stats.time);
    last = stats.iter;
    decade = min(decade,currentDecade);
end
end
