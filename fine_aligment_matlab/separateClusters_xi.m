%separateClusters   separate particles that are clustered in a
%superparticle (NOT USED ANYMORE)
%
% SYNOPSIS:
%  newSuperParticles = separateClusters(finalParticles, USE_GPU, nClust)
% INPUT:
%   finalParticles: the set of all aligned particles after bootstrapping.
%   USE_GPU: use gpu or not
%   nClust: number of clusters
%
% OUTPUT:
%   newSuperParticles: cell array of the separated clusters
%
% (C) Copyright 2018-2020      
% Faculty of Applied Sciences
% Delft University of Technology
%
% Hamidreza Heydarian, November 2020.
%
% Licensed under the Apache License, Version 2.0 (the "License");
% you may not use this file except in compliance with the License.
% You may obtain a copy of the License at
%    http://www.apache.org/licenses/LICENSE-2.0

function [newSuperParticles,newParticles] = separateClusters_xi(finalParticles,superParticles, USE_GPU, nClust)

N = numel(finalParticles);      % the number of particles
% scale = 10;                    % Gaussian scale xi11.12
% selfSim = zeros(1,N);           % self similarity of the particles
selfSim = ones(1,N); 
fvaldis = zeros(N,N);           % dissimilarity matrix
% nClust = 3;    % the number of clusters
center = mean(superParticles); % Translate to center

%compute the self similarities
% for i=1:N
%     scale = mean(double(finalParticles{1,i}.sigma)); % xi 11.12
%     selfSim(i) = GaussTransform(finalParticles{1,i}.points, finalParticles{1,i}.points, scale, USE_GPU);
% end    

% compute the dissimilarities
k=1;
for i=1:N-1
    for j=i+1:N
        scale = mean(double(finalParticles{1,i}.sigma)); %xi 11.12
        fvaldis(i,j) = 1- GaussTransform(finalParticles{1,i}.points, finalParticles{1,j}.points, scale, USE_GPU);
%           fvaldis(i,j) = GaussTransform(finalParticles{1,i}.points, finalParticles{1,j}.points, scale, USE_GPU);
        k=k+1;
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
D = fvaldis+fvaldis';                   % convert upper-triangular matrix to full similarity matrix
% D = max(D(:))-D;                                                     % convert to dissimilarity
% D = D - diag(diag(D)); 
% D = D/max(D(:));

% Y = mdscale(D,2,'Criterion','metricstress'); % D is a real symmetric non-negative matrix
Y = mdscale(D,2,'Criterion','stress');
idxxx = kmeans(Y, 2);
figure
c = 'rgbymcwk';
gscatter(Y(:,1),Y(:,2),idxxx,c(1:nClust));


newSuperParticles = cell(1,nClust);
newParticles = cell(1,nClust);
for j=1:nClust
    ID = find(idxxx==j);
    particles = cell(1);
    for i=1:numel(ID)
        newSuperParticles{1,j} = [newSuperParticles{1,j};finalParticles{1,ID(i)}.points-center];
        if j == 2
           particles{1,i}.points = -(finalParticles{1,ID(i)}.points-center); 
%            particles{1,i}.gt_model = -(finalParticles{1,ID(i)}.gt_model-center);
        else
           particles{1,i}.points = finalParticles{1,ID(i)}.points-center;  
%            particles{1,i}.gt_model = finalParticles{1,ID(i)}.gt_model-center;
        end
        particles{1,i}.sigma = finalParticles{1,ID(i)}.sigma;
    end
    newParticles{1,j} = particles;
end

end