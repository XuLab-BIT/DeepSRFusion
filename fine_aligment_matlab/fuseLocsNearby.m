function newLocs = fuseLocsNearby(particles, dist)
% Input:
%   locs: nx3 array, each row represents a point's coordinates [x, y, z]
%   dist: Fusion distance threshold
% Output:
%   newLocs: mx3 array, representing the fused point set

useNew = 1;  % Use new fusion logic
locs = particles.points;
if useNew
    % Neighbor search
    neighbors = rangesearch(locs, locs, dist);
    numOfNB = cellfun(@length, neighbors);
    
    % Check the size of connections
    totalConnections = sum(numOfNB - 1) / 2;
    assert(mod(totalConnections, 1) == 0, 'Invalid number of connections.');
    connections = zeros(totalConnections, 2);
    
    % Build connection graph
    currentS = 0;
    for k = 1:length(neighbors)
        idx = neighbors{k} > k;
        nn = sum(idx);
        if nn > 0
            connections(currentS+1:currentS+nn, 1) = k;
            connections(currentS+1:currentS+nn, 2) = neighbors{k}(idx);
        end
        currentS = currentS + nn;
    end
    
    % Fusion logic
    grpIdx = zeros(length(neighbors), 1);
    currentGrp = 0;
    while any(numOfNB > 1)
        currentGrp = currentGrp + 1;
        [~, idxTakeOut] = max(numOfNB);
        selectedCon = connections(connections(:, 1) == idxTakeOut | connections(:, 2) == idxTakeOut, :);
        primaryNB = unique(selectedCon(:));
        grpIdx(primaryNB) = currentGrp;
        con2rm = ismember(connections, primaryNB);
        lCon2rm = sum(con2rm, 2) >= 1;
        con2rm = connections(lCon2rm, :);
        nNBRm = histcounts(con2rm(:), 1:length(numOfNB)+1);
        numOfNB = numOfNB - nNBRm';
        connections(lCon2rm, :) = [];
    end
    
    % Process unfused points
    currentGrp = currentGrp + 1;
    lZero = grpIdx == 0;
    grpIdx(lZero) = currentGrp:currentGrp-1+sum(lZero);
    
    % Calculate new points
    nLocsFused = accumarray(grpIdx, 1);
    newLocs = zeros(length(nLocsFused), 3);  % Initialize output array
    newLocs(:, 1) = accumarray(grpIdx, locs(:, 1)) ./ nLocsFused;  % Calculate x coordinate
    newLocs(:, 2) = accumarray(grpIdx, locs(:, 2)) ./ nLocsFused;  % Calculate y coordinate
    newLocs(:, 3) = accumarray(grpIdx, locs(:, 3)) ./ nLocsFused;  % Calculate z coordinate
else
    % Old logic (omitted)
    % If you need to support old logic, add code here
    error('Old logic not implemented, please set useNew = 1.');
end
end