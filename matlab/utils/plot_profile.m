function ax = plot_profile(P, ax)
%PLOT_PROFILE Plots the insulator creepage profile (r-z cross-section).
%   Zone colors: top surface (blue), bottom surface (red), core (gray).
if nargin < 2 || isempty(ax), figure('Color','w'); ax = gca; end
hold(ax,'on'); axis(ax,'equal'); box(ax,'on');
col = {[0 0.45 0.74],[0.85 0.33 0.1],[0.5 0.5 0.5]};
rz = P.rz;
for k = 1:size(rz,1)-1
    zn = P.edge_zone(k);
    if zn == 0
        plot(ax, rz(k:k+1,1), rz(k:k+1,2), ':k');
        plot(ax,-rz(k:k+1,1), rz(k:k+1,2), ':k');
    else
        plot(ax, rz(k:k+1,1), rz(k:k+1,2), '-', 'Color', col{zn}, 'LineWidth', 1.2);
        plot(ax,-rz(k:k+1,1), rz(k:k+1,2), '-', 'Color', col{zn}, 'LineWidth', 1.2);
    end
end
xlabel(ax,'r [cm]'); ylabel(ax,'z [cm]');
title(ax, strrep(P.name,'_','\_'));
end
