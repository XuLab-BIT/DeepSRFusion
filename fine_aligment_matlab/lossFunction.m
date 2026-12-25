function loss = lossFunction(theta, refLocs, x, y, z, distCutoff, distMode)
    % 解包参数
    xsigma = theta(1);
    ysigma = theta(2);
    zsigma = theta(3);
    
    % 调用原始函数
    sumDist = gauss_dist(refLocs, x, y, z, xsigma, ysigma, zsigma, distCutoff, distMode);
    
    % 定义损失值（例如最小化 sumDist 的负值）
    loss = -sum(sumDist(:));  % 负号是因为优化器默认最小化损失
end