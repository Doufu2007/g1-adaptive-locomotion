"""Two adjoining boxes in metres."""
def boxes(edge,h):
 return [[(left+right)/2,0.,(top-.3)/2,(right-left)/2,4.,(.3+top)/2] for left,right,top in [(-4.,edge,0.),(edge,12.,h)]]
