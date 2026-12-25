function [filteredCloud, indices] = statisticalOutlierRemoval(pointCloud, searchRadius, stdDevMul)  
    % pointCloud: Nx3 matrix, where N is the number of points, each row represents a point's coordinates (x, y, z)
    % searchRadius: Search radius, used to define the neighborhood for each point
    % stdDevMul: Standard deviation multiplier, determines the threshold
  
    % Initialize output variables
    N = size(pointCloud, 1);  
    filteredCloud = zeros(N, 3);  
    indices = false(N, 1);  
  
    % Calculate distances between all pairs of points
    distances = pdist2(pointCloud, pointCloud);  
      
    % Create an adjacency matrix that stores which points are within the search radius
    adjacencyMatrix = distances <= searchRadius;  
      
    % Iterate over each point
    for i = 1:N  
        % Get neighbors of the i-th point (excluding the i-th point itself)
        neighbors = find(adjacencyMatrix(i, :) & ~eq(1:N, i));  
          
        % If there are not enough neighbors, skip this point
        if isempty(neighbors)  
            continue;  
        end  
          
        % Calculate distances from the i-th point to its neighbors
        neighborDistances = distances(i, neighbors);  
          
        % Calculate mean and standard deviation of neighbor distances
        meanDist = mean(neighborDistances);  
        stdDist = std(neighborDistances);  
          
        % If the i-th point's average distance to neighbors exceeds the threshold, treat it as an outlier
        if meanDist > stdDevMul * stdDist  
            continue; % Or you can add another flag to indicate this is an outlier
        else  
            % If the point is not an outlier, add it to filteredCloud and update indices
            filteredCloud(end+1,:) = pointCloud(i,:);  
            indices(end+1) = true;  
        end  
    end  
      
    % If filteredCloud is empty, return the original point cloud and indices
    if isempty(filteredCloud)  
        filteredCloud = pointCloud;  
        indices = true(N, 1);  
    end
    
    rows_to_keep = any(filteredCloud  ~= 0, 2);
    filteredCloud  = filteredCloud(rows_to_keep, :);
    indices = indices(rows_to_keep, :);
end  
  
% Example usage
% Assume you have a point cloud called myPointCloud, which is an Nx3 matrix, where N is the number of points
% myPointCloud = ...; % Replace this with your actual point cloud data
% Call the function to remove outliers
% [filteredCloud, indices] = statisticalOutlierRemoval(myPointCloud, 0.1, 1.5);  
% filteredCloud contains the point cloud without outliers, indices is a logical array indicating which points are kept
