function root = startup_project()
%STARTUP_PROJECT Adds the project folders to the MATLAB path.
%   root = startup_project() returns the repository root folder.
%
%   Usage:  cd <repo>/matlab ; startup_project

here = fileparts(mfilename('fullpath'));
addpath(here);
subs = {'config','geometry','environment','flashover','fem','timeseries','analysis','utils'};
for k = 1:numel(subs)
    addpath(fullfile(here, subs{k}));
end
root = fileparts(here);
end
