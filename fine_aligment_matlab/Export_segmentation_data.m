% Author: XiJiayi, 2024.12.26
% Label data based on sites
%% Load data
site_number = saveloc.loc.sitenumbers;
% site_number = saveloc.loc.group_input;
x = saveloc.loc.xnm;
y = saveloc.loc.ynm;
z = saveloc.loc.znm;
xy_uncertainty= saveloc.loc.locprecnm;
z_uncertainty = saveloc.loc.locprecznm;
% Get unique label values
uniqueLabels = unique(site_number);
particles = cell(1);
%% Loop to segment data by labels
% Labels not selected are 0, so start from 2
for i = 2:length(uniqueLabels)
    label = uniqueLabels(i);    
    % Find all points with this label
    idx = site_number == label;
    % Store these points in a cell array
    particles{i-1}.points = [x(idx),y(idx),z(idx)];
    particles{i-1}.sigma = xy_uncertainty(idx);
    particles{i-1}.sigmaz = z_uncertainty(idx);
    % Translate to origin
    pc = particles{i-1}.points;
    centroid = mean(pc, 1);  % Compute mean along first dimension (spatial dimensions) to get centroid
    pc = pc-centroid;
    particles{1,i-1}.points =  pc;
    
end

visualizeSMLM3D(particles{1,6}.points,10);
% npc_data = saveloc.loc;
%%
data = h5read('D:\xijiayi\���ݼ�\resi\Figure2,EDF06,EDF07\DNA-PAINT\DNA-PAINT_imaging\DNA-PAINT_R1,R2,R3,R4_apicked.hdf5', '/locs');
site_number = data.group;
% site_number = saveloc.loc.group_input;
x = double(data.x*100);
y = double(data.y*100);
z = double(data.z);
xy_uncertainty= double(data.lpx*100);
z_uncertainty = double(data.lpx*100);
% Get unique label values
uniqueLabels = unique(site_number);
particles = cell(1);
%% Loop to segment data by labels
% Labels not selected are 0, so start from 2
for i = 2:length(uniqueLabels)
    label = uniqueLabels(i);    
    % Find all points with this label
    idx = site_number == label;
    % Store these points in a cell array
    particles{i-1}.points = [x(idx),y(idx),z(idx)];
    particles{i-1}.sigma = xy_uncertainty(idx);
    particles{i-1}.sigmaz = z_uncertainty(idx);
    % Translate to origin
    pc = particles{i-1}.points;
    centroid = mean(pc, 1);  % Compute mean along first dimension (spatial dimensions) to get centroid
    pc = pc-centroid;
    particles{1,i-1}.points =  pc;
    
end
 for j = 1:numel(particles)       
    particles{1,j}.points =  double(particles{1,j}.points);
    particles{1,j}.sigma =  double(particles{1,j}.sigma);
    particles{1,j}.sigmaz =  double(particles{1,j}.sigmaz);
 end
    
visualizeSMLM3D(particles{1,2}.points,10);
% filename = 'D:\xijiayi\���ݼ�\resi\Figure2,EDF06,EDF07\RESI\RESI result\RESI_R1,R2,R3,R4_multi.hdf5';
% h5disp(filename);
%% 
% Load CSV file
data = readtable('D:\xijiayi\data\201113_U2OS-Nup96-SNAP-AF647-anti-Nup133-CF660C_cell3_sml.csv');

filePath = 'D:\xijiayi\data\2d\nup96\Halo_O2AF647_181214_1_sml.csv';
opts = detectImportOptions(filePath);
opts.DataLines = [2, 43768]; % The last row is the header
data = readtable(filePath, opts);

% Remove rows where sitenumbers is 0 (abnormal values)
data(data.sitenumbers == 0, :) = [];
% Get unique sitenumbers values
unique_sitenumbers = unique(data.sitenumbers);
% Initialize cell array to store grouped data
num_groups = length(unique_sitenumbers);
particles = cell(1,num_groups);

% Loop through each unique sitenumbers value
for i = 1:num_groups
    % Get indices corresponding to current sitenumbers value
    group_indices = data.sitenumbers == unique_sitenumbers(i);
    
    % Get xnm and ynm data for current group and store in points
    pc = [data.xnm(group_indices), data.ynm(group_indices)];
    pc(:, 3) = 0; % Set all values in the third column to 0
    centroid = mean(pc, 1);  % Compute mean along first dimension (spatial dimensions) to get centroid
    pc = pc-centroid;
    particles{i}.points = pc;
    
    % Get locprecnm data for current group and store in sigma
    particles{i}.sigma = data.locprecnm(group_indices);
end
visualizeSMLM3D(particles{1,4}.points,10);

%% Two-color data organization
data = readtable('D:\xijiayi\data\201021_U2OS-Nup96-SNAP-AF647-anti-Nup153-CF680_cell3_sml.csv');
% Remove rows where sitenumbers is 0 (abnormal values)
data(data.sitenumbers == 0, :) = [];
% Get unique sitenumbers values
unique_sitenumbers = unique(data.sitenumbers);
% Initialize cell array to store grouped data
num_groups = length(unique_sitenumbers);
particles = cell(1,num_groups);

% Loop through each unique sitenumbers value

for i = 1:num_groups
% Get indices corresponding to current sitenumbers value
    group_indices = data.sitenumbers == unique_sitenumbers(i);
    layer1_indices = data.layer == 1;
    layer2_indices = data.layer == 2;
    % Get xnm and ynm data for current group and store in points
    pc1 = [data.xnm(group_indices&layer1_indices), data.ynm(group_indices&layer1_indices),data.znm(group_indices&layer1_indices)];
%     pc1 = [data.xnm(group_indices), data.ynm(group_indices),data.znm(group_indices)];
    pc1 = pc1- mean(pc1, 1);
    pc2 = [data.xnm(group_indices&layer2_indices), data.ynm(group_indices&layer2_indices),data.znm(group_indices&layer2_indices)];
    pc2 = pc2- mean(pc2, 1);
    particles{i}.points = pc1;
    particles{i}.points_anti = pc2;
    % Get locprecnm data for current group and store in sigma
    particles{i}.sigma(:,1) = data.locprecnm(group_indices);
    particles{i}.sigma(:,2) = data.locprecznm(group_indices);
end
visualizeSMLM3D(particles{1,1}.points,10);

%%
data = saveloc.loc;
% Get unique sitenumbers values
unique_sitenumbers = unique(data.sitenumbers);
% Initialize cell array to store grouped data
num_groups = length(unique_sitenumbers);
particles = cell(1,num_groups);

% Loop through each unique sitenumbers value

for i = 2:num_groups
% Get indices corresponding to current sitenumbers value
    group_indices = data.sitenumbers == unique_sitenumbers(i);
    layer1_indices = data.layer == 1;
    layer2_indices = data.layer == 2;
    % Get xnm and ynm data for current group and store in points
    pc1 = [data.xnm(group_indices&layer1_indices), data.ynm(group_indices&layer1_indices),data.znm(group_indices&layer1_indices)];
%     pc1 = [data.xnm(group_indices), data.ynm(group_indices),data.znm(group_indices)];
    pc1 = pc1- mean(pc1, 1);
    pc2 = [data.xnm(group_indices&layer2_indices), data.ynm(group_indices&layer2_indices),data.znm(group_indices&layer2_indices)];
    pc2 = pc2- mean(pc2, 1);
    particles{i-1}.points = pc1;
    particles{i-1}.points_anti = pc2;
    % Get locprecnm data for current group and store in sigma
    particles{i-1}.sigma(:,1) = data.locprecnm(group_indices);
    particles{i-1}.sigma(:,2) = data.locprecznm(group_indices);
end
visualizeSMLM3D(particles{1,17}.points,10);
visualizeSMLM3D(particles{1,15}.points_anti,10);