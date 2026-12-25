function density = visualizeSMLM3D(data, sigma, show)

    if nargin < 3
        show = 1;
    end
    % add Fast Gauss Transform path (change to your local directory)
    addpath(genpath('FGT'));

%     tic

    N = size(data,1);
    % sigma  = 0.025;                                           % the choice of sigma depends on the dataset

    q = ones(1,N);                                          % weight for each point, set to 1 as default
    epsilon = 1e-4;                                         % tolerance for the accuracy of Gauss Transform approximation
%     density = figtree( data', sigma, q, data', epsilon)/N;  % density is the color used in scatter plot    
    density = 1; % 不知道这个density是干什么用的 先随便换一个

    if show
        figure;
%         visulaization
%         scatter3(data(:,1),data(:,2), data(:,3), 1, density, '.');
%         scatter3(data(:,1),data(:,2), data(:,3), 1 ,'r', '.');
%         colormap(hot);
%         set(gca,'Color','k')                                    % the background should be black for the hot colormap
%         axis square;

%% 更好看的
       colormap jet; 
       c = data(:,3); % 用z值作为颜色索引
       scatter3(data(:,1),data(:,2), data(:,3),5 ,c,'filled');
       colorbar; 
%        colormap(slanCM('rainbow'))
%        colormap(hot);
       set(gca,'Color','k');
       ax=gca;
       ax.XLim = [-80 80];
       ax.YLim = [-80 80];
       ax.ZLim = [-80 80];
%        ax.XLim = [-1 1];
%        ax.YLim = [-1 1];
%        ax.ZLim = [-1 1];
%        ax.XLim = [-200 200 ];
%        ax.YLim = [-200  200 ];
%        ax.ZLim = [-200  200 ];

       grid off;
       axis square;

    end

%     toc

end