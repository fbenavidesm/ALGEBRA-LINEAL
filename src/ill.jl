"""
    ill(n::Int)

"""
function ill(n::Int)
    A = rand(n, n) + 5.0 * I
    for j = 1:n	
    	i = rand(1:n)
	A[i, j] = 1e-8
    end
    A[1,1]=1e-8
    return A
end
