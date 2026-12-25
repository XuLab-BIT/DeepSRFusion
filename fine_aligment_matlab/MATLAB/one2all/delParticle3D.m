%one2all   remove localization data of index idx from fused particles fusedParticles
% of particles
%
%   SYNOPSIS:
%       S = delParticle(Particles, fusedParticles, idx)
%
%   Input: 
%       Particles: Cell array of original particles of size 1xN
%       fusedParticles: Cell array of fused particles
%       idx: index of the particle to be removed
%
%   Output:
%       S: Cell array of fusedParticles without Particles{1,idx}
%
%   NOTE:
%       This function removes the Particles{1,idx} from the stacked
%       fusedParticles.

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


function [curweight, S] = delParticle3D(Particles, fusedParticles, idx, weight)
% % function [curweight, S] = delParticle(Particles, fusedParticles, idx)
    
    curweight = weight;
    S = fusedParticles;
    particlesSize = 0;
    
    for i=1:idx-1
            
        particlesSize = particlesSize + size(Particles{1,i}.points, 1);
        
    end
    
   curParticleSize = size(Particles{1,idx}.points, 1); % 待删除的particle的大小
   
   % 添加边界检查，防止索引超出范围
   startIdx = particlesSize + 1;
   endIdx = particlesSize + curParticleSize;
   
   % 检查索引是否在有效范围内
   if startIdx <= size(S.points, 1) && endIdx <= size(S.points, 1) && startIdx <= endIdx
       % 删除指定范围的行
       S.points(startIdx:endIdx, :) = [];
       if isfield(S, 'sigma') && size(S.sigma, 1) >= endIdx
           S.sigma(startIdx:endIdx, :) = [];
       end
   else
       % 如果索引超出范围，输出警告信息并跳过删除操作
       warning('delParticle3D: Index out of bounds. particlesSize=%d, curParticleSize=%d, S.points size=[%d,%d]', ...
               particlesSize, curParticleSize, size(S.points, 1), size(S.points, 2));
       disp(['Attempted to delete rows ' num2str(startIdx) ':' num2str(endIdx) ...
             ' from matrix with ' num2str(size(S.points, 1)) ' rows']);
   end
%    curweight(particlesSize+1:(particlesSize + curParticleSize),:) = []; 
%    下面一行
   
end