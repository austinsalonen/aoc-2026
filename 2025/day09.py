
test = ['7,1','11,1','11,7','9,7,','9,5','2,5','2,3','7,3']

def largest(points):
    points = [list(map(int, pt.split(',')) for pt in points]
    print(points)

assert 50 == largest(test)
