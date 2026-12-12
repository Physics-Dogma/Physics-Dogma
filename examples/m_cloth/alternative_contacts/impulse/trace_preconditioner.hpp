#pragma once
#include <Eigen/SparseCholesky>

// P = I+B(A_SS)^(-1)B^T. S is the active contact support (cloth and
// robot coordinates in the rows of B). The off-support cloth still moves
// in every application of the true PCG operator through the full FEM solve.
// Only this preconditioner treats its off-support displacements as zero.
class TracePreconditioner {
    using Sparse = Eigen::SparseMatrix<double>;
    using RowSparse = Eigen::SparseMatrix<double,Eigen::RowMajor>;
    using Vector = Eigen::VectorXd;

    RowSparse jacobian_;
    Eigen::SimplicialLDLT<Sparse> local_factor_;
public:
    TracePreconditioner(const RowSparse& B, const Sparse& cloth, const Eigen::MatrixXd* arm) {
        std::vector<int> local(B.cols(), -1), global;
        for (int i=0; i<B.rows(); ++i) {
            for (RowSparse::InnerIterator p(B, i); p; ++p) {
                if (p.value()==0 || local[p.col()]>=0) continue;
                local[p.col()]=static_cast<int>(global.size());
                global.push_back(p.col());
            }
        }
        const int count=static_cast<int>(global.size());
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(B.nonZeros());
        for(int i=0;i<B.rows();++i)
            for(RowSparse::InnerIterator p(B,i);p;++p)
                if(p.value()!=0) entries.emplace_back(i,local[p.col()],p.value());
        jacobian_.resize(B.rows(),count);
        jacobian_.setFromTriplets(entries.begin(),entries.end());
        entries.clear();
        for (int j=0;j<count;++j) {
            const int c=global[j];
            if(c<cloth.cols()){
                for(Sparse::InnerIterator p(cloth,c);p;++p)
                    if(local[p.row()]>=0 && p.value()!=0) entries.emplace_back(local[p.row()],j,p.value());
            }else{
                for(int r=0;r<arm->rows();++r)
                    if(local[cloth.cols()+r]>=0)
                        entries.emplace_back(local[cloth.cols()+r],j,(*arm)(r,c-cloth.cols()));
            }
        }
        Sparse metric(count,count);
        metric.setFromTriplets(entries.begin(),entries.end());
        Sparse tangent=jacobian_.transpose()*jacobian_;
        tangent+=metric;
        local_factor_.compute(tangent);
        if(local_factor_.info()!=Eigen::Success || local_factor_.vectorD().minCoeff()<=0)
            throw std::runtime_error("impulse: contact-support preconditioner is not positive definite");
    }
    Vector apply(const Vector& r) const {
        return r-jacobian_*local_factor_.solve(jacobian_.transpose()*r);
    }
    int dofs() const { return jacobian_.cols(); }
};
