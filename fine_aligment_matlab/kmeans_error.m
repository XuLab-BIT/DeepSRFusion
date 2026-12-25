function [compactness,distances_all,ptc] = kmeans_error(ptc)
%
%
% ptc = finalParticles*100;

% Determine the number of clusters
k = 2; 
% Perform K-Means clustering
[idx, C] = kmeans(ptc, k,'Replicates', 10);
% Initialize cluster compactness metric
compactness = 0;
distances_all = [];
for i = 1:k
    cluster_points = ptc(idx == i, :);
    center = C(i, :);
%     distances = pdist2(cluster_points, repmat(center, size(cluster_points, 1), 1));
    distances = pdist2(cluster_points, center);
    distances_all(idx == i, :) = distances;
    compactness = compactness + mean(distances);
end
compactness = compactness / k; % Average to get the cluster compactness of points1

% Visualize clustering results
% figure;
% colors = parula(k); % Generate k different colors
% for i = 1:k
%     cluster_points = ptc(idx == i, :);
%     scatter3(cluster_points(:, 1), cluster_points(:, 2), cluster_points(:, 3), 5, colors(i, :), 'filled');
%     hold on;
% %     Plot cluster center
%     scatter3(C(i, 1), C(i, 2), C(i, 3), 100, 'k', 'filled', 'MarkerEdgeColor', 'k');
% end
% set(gca, 'Color', 'k');  % Axis area background is black
% xlim([-100, 100]); % X-axis
% ylim([-100, 100]); % Y-axis
% zlim([-100, 100]);   % Z-axis
% xlabel('X');
% ylabel('Y');
% zlabel('Z');
% grid off;
% axis square; % Set axis equal scale

%%
% flipud(jet)
load("jet_4.mat");
figure;
 colormap(flipud(turbo)); % Use 'jet' colormap (can be replaced with 'hot', 'parula', 'hsv', etc.)
%colormap(jet_4); % Use 'jet' colormap (can be replaced with 'hot', 'parula', 'hsv', 'turbo', 'autumn', etc.)
scatter3(ptc(:,1), ptc(:,2),ptc(:,3), 2, distances_all, 'filled');

% Add colorbar
caxis([0,10]);
colorbar;
xlabel('X');
ylabel('Y');
zlabel('Z');

xlim([-100, 100]); % X-axis
ylim([-100, 100]); % Y-axis
zlim([-100, 100]);   % Z-axis

set(gca, 'Color', 'k', ...    % Axis area background is black
         'GridColor', 'w', ... % Grid line color is white (if grid is enabled)
         'XColor', 'k', ...    % X-axis color is white
         'YColor', 'k', ...    % Y-axis color is white
         'ZColor', 'k');      % Z-axis color is white

grid off;                     % Turn off grid
axis square;


