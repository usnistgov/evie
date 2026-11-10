function curves = contourMatrixToCell(C)
%CONTOURMATRIXTOCELL  Convert a contourc output matrix into a cell array of curves.
%
%   CURVES = CONTOURMATRIXTOCELL(C) parses the contour matrix C by stepping
%   through the columns, extracting the number of vertices for each contour
%   block and storing the corresponding (x,y) points in a cell array. This
%   utility is used throughout the Img_Seg toolbox to handle contour data.
%
%   Inputs:
%     C      - Contour matrix returned by contourc. The matrix has the
%              format [level nVertices x1 x2 ... xn; 0.5 nVertices y1 y2
%              ... yn] for each contour block.
%
%   Outputs:
%     curves - 1xN cell array where each cell contains an Mx2 matrix of
%              (x,y) coordinates for a single closed contour.
%
%   Example:
%     C      = contourc(img, [0.5 0.5]);
%     curves = contourMatrixToCell(C);
%
%   See also:
%     maskLevelSet, contourc
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

curves = {};
i = 1;
while i < size(C,2)
    level   = C(1,i);           %#ok<NASGU> – always 0.5 in our use case
    nVerts  = C(2,i);
    pts = C(:,i+1:i+nVerts)';
    curves{end+1} = pts;        %#ok<AGROW>
    i = i + nVerts + 1;
end
end