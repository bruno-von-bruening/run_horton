! Blocked global LISA quadrature. All arrays are owned by the caller or by one OpenMP worker.
module lisa_grid_kernel
    use iso_c_binding
    use ieee_arithmetic, only: ieee_is_finite
    implicit none
    private
    public :: lisa_grid, lisa_sc_update

contains
    subroutine evaluate_basis(n, xyz, centers, ranges, orders, alpha, norm, basis, doubled)
        integer, intent(in) :: n, ranges(:)
        real(c_double), intent(in) :: xyz(:,:), centers(:,:), orders(:), alpha(:), norm(:)
        real(c_double), intent(out) :: basis(:,:)
        logical, optional, intent(in) :: doubled(:)
        real(c_double) :: r2(n), power(n)
        integer :: a, i, k, last

        ! Each atom's squared distances are shared by all its radial primitives.
        do a=1,size(centers,2)
            do k=1,n
                r2(k)=sum((xyz(:,k)-centers(:,a))**2)
            enddo

            ! Squaring the unnormalized amplitude doubles the exponent on this same center.
            if (present(doubled)) then
                if (doubled(a)) then
                    last=ranges(a+1)
                    power=exp(-alpha(last)*r2)
                    basis(:n,last)=norm(last)*power
                    do i=last-1,ranges(a)+1,-1
                        power=power*power
                        basis(:n,i)=norm(i)*power
                    enddo
                    cycle
                endif
            endif

            ! Other shell sequences retain their individual exponents and radial orders.
            do i=ranges(a)+1,ranges(a+1)
                if (orders(i)==2) then
                    power(:n)=r2(:n)
                else if (orders(i)==1) then
                    power(:n)=sqrt(r2(:n))
                else
                    power(:n)=r2(:n)**(orders(i)/2)
                endif
                basis(:n,i)=norm(i)*exp(-alpha(i)*power(:n))
            enddo
        enddo
    end subroutine

    subroutine form_model(n,coeff,basis,trial)
        integer, intent(in) :: n
        real(c_double), intent(in) :: coeff(:),basis(:,:)
        real(c_double), intent(out) :: trial(:)
        integer :: i

        ! The same shell order forms the model for derivatives, SC updates and entropy history.
        trial(:n)=0
        do i=1,size(coeff)
            trial(:n)=trial(:n)+coeff(i)*basis(:n,i)
        enddo
    end subroutine

    subroutine lisa_sc_update(ng,na,nf,points,centers,ranges,orders,alpha,norm,rho,weights,coeff, &
                              cutoff,block_size,tile_size,workers,promol,updated) bind(C)
        integer(c_int), value :: ng,na,nf,block_size,tile_size,workers
        real(c_double), value :: cutoff
        integer(c_int), intent(in) :: ranges(na+1)
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf)
        real(c_double), intent(in) :: rho(ng),weights(ng),coeff(nf)
        real(c_double), intent(out) :: promol(ng),updated(nf)
        real(c_double), allocatable :: basis(:,:),factor(:),partial(:)
        integer :: nb,tile,threads,b,first,last,start,stop,n,k,i,a
        logical :: doubled(na)

        ! Check each atom's Gaussian exponent sequence once, before distributing the grid.
        doubled=.false.
        do a=1,na
            first=ranges(a)+1
            last=ranges(a+1)
            if (last<=first) cycle
            doubled(a)=all(orders(first:last)==2) .and. alpha(last)>0 .and. &
                       all(alpha(first:last-1)==2*alpha(first+1:last))
        enddo

        ! Each worker holds one basis tile while producing its block's shell populations.
        nb=1+(ng-1)/block_size
        tile=min(tile_size,block_size,ng)
        threads=min(workers,nb)
        updated=0
        !$omp parallel num_threads(threads) default(shared) &
        !$omp private(b,first,last,start,stop,n,k,i,basis,factor,partial)
        allocate(basis(tile,nf),factor(tile),partial(nf))
        !$omp do ordered schedule(dynamic,1)
        do b=1,nb
            first=1+(b-1)*block_size
            last=first+min(block_size-1,ng-first)
            partial=0
            do start=first,last,tile
                n=min(tile,last-start+1)
                stop=start+n-1
                call evaluate_basis(n,points(:,start:stop),centers,ranges,orders,alpha,norm,basis,doubled)
                call form_model(n,coeff,basis,promol(start:stop))

                ! Preserve HORTON's full model and its two density cutoffs for the population update.
                if (all(rho(start:stop)<cutoff)) cycle
                do k=1,n
                    if (rho(start+k-1)<cutoff .or. promol(start+k-1)<cutoff) then
                        factor(k)=0
                    else
                        factor(k)=weights(start+k-1)*(rho(start+k-1)/promol(start+k-1))
                    endif
                enddo
                do i=1,nf
                    partial(i)=partial(i)+dot_product(basis(:n,i),factor(:n))
                enddo
            enddo

            ! Sum the block integrals in grid order regardless of the OpenMP worker schedule.
            !$omp ordered
            updated=updated+partial
            !$omp end ordered
        enddo
        !$omp end do
        deallocate(basis,factor,partial)
        !$omp end parallel
        updated=coeff*updated
    end subroutine

    subroutine add_pairs(n,basis,s,ptr,cols,amplitude_cutoff,h)
        integer, intent(in) :: n,ptr(:),cols(:)
        real(c_double), intent(in) :: basis(:,:),s(:),amplitude_cutoff
        real(c_double), intent(inout) :: h(:)
        real(c_double) :: u(n),pair,scale(n)
        logical :: active(size(basis,2))
        integer :: i,j,p,k

        ! A Hessian pair is a signed dot product of two curvature-weighted shell amplitudes.
        if (amplitude_cutoff>0) then
            scale=sqrt(abs(s))
            do i=1,size(active)
                active(i)=any(scale*abs(basis(:n,i))>=amplitude_cutoff)
            enddo
        else
            do i=1,size(active)
                active(i)=any(basis(:n,i)/=0)
            enddo
        endif

        ! Share each retained weighted column across its partners.
        do i=1,size(active)
            if (.not.active(i)) cycle
            u(:n)=s(:n)*basis(:n,i)
            do p=ptr(i)+1,ptr(i+1)
                j=cols(p)+1
                if (.not.active(j)) cycle
                pair=0
                !$omp simd reduction(+:pair)
                do k=1,n
                    pair=pair+u(k)*basis(k,j)
                enddo
                h(p)=h(p)+pair
            enddo
        enddo
    end subroutine

    subroutine accumulate_tile(n,ids,basis,trial,rho,weights,cutoff,amplitude_cutoff,positive,deriv,ptr,cols,value,grad,h)
        integer, intent(in) :: n,ids(:),deriv,ptr(:),cols(:)
        real(c_double), intent(inout) :: basis(:,:),value,grad(:),h(:)
        real(c_double), intent(in) :: trial(:),rho(:),weights(:),cutoff,amplitude_cutoff
        logical(c_bool), intent(in) :: positive
        real(c_double) :: factor(n),curvature(n),ratio,pop
        integer :: k,i,q

        ! Evaluate the scalar integrand and only the derivative weights requested by the solver.
        do k=1,n
            q=ids(k)
            pop=weights(q)*rho(q)
            if (positive) then
                value=value+pop*(log(rho(q))-log(trial(k)))
                factor(k)=pop
                curvature(k)=pop
            else if (trial(k)>=cutoff) then
                ratio=rho(q)/trial(k)
                value=value+pop*log(ratio)
                if (deriv>=1) factor(k)=weights(q)*ratio
                if (deriv==2) curvature(k)=factor(k)/trial(k)
            else
                factor(k)=0
                curvature(k)=0
            endif
        enddo
        if (deriv==0) return

        ! Positive Newton normalizes the basis first to avoid inverse-density squares in the tails.
        do i=1,size(grad)
            if (positive) basis(:n,i)=basis(:n,i)/trial(:n)
            grad(i)=grad(i)-dot_product(basis(:n,i),factor(:n))
        enddo
        if (deriv==2) call add_pairs(n,basis,curvature,ptr,cols,amplitude_cutoff,h)
    end subroutine

    subroutine lisa_grid(ng,na,nf,points,centers,ranges,orders,alpha,norm,ptr,cols,rho,weights,active, &
            coeff,model,supplied,positive,deriv,cutoff,block_size,tile_size,workers, &
            promol,value,grad,hessian,status) bind(C)
        integer(c_int), value :: ng,na,nf,deriv,block_size,tile_size,workers
        logical(c_bool), value :: supplied,positive
        real(c_double), value :: cutoff
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf)
        real(c_double), intent(in) :: rho(*),weights(*),coeff(*),model(*)
        logical(c_bool), intent(in) :: active(*)
        integer(c_int), intent(in) :: ranges(na+1),ptr(nf+1),cols(*)
        real(c_double), intent(out) :: promol(*),value,grad(*),hessian(*)
        integer(c_int), intent(out) :: status
        ! Keep the original C entry point for callers using exact-zero tile screening.
        call lisa_grid_screened(ng,na,nf,points,centers,ranges,orders,alpha,norm,ptr,cols,rho,weights,active, &
            coeff,model,supplied,positive,deriv,cutoff,0.0_c_double,block_size,tile_size,workers,promol,value,grad,hessian,status)
    end subroutine

    subroutine lisa_grid_screened(ng,na,nf,points,centers,ranges,orders,alpha,norm,ptr,cols,rho,weights,active, &
            coeff,model,supplied,positive,deriv,cutoff,amplitude_cutoff,block_size,tile_size,workers, &
            promol,value,grad,hessian,status) bind(C,name="lisa_grid_screened")
        integer(c_int), value :: ng,na,nf,deriv,block_size,tile_size,workers
        logical(c_bool), value :: supplied,positive
        real(c_double), value :: cutoff,amplitude_cutoff
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf)
        real(c_double), intent(in) :: rho(*),weights(*),coeff(*),model(*)
        logical(c_bool), intent(in) :: active(*)
        integer(c_int), intent(in) :: ranges(na+1),ptr(nf+1),cols(*)
        real(c_double), intent(out) :: promol(*),value,grad(*),hessian(*)
        integer(c_int), intent(out) :: status
        real(c_double), allocatable :: basis(:,:),g(:),h(:),total_h(:),xyz(:,:),trial(:)
        integer, allocatable :: selected(:)
        real(c_double) :: v
        integer :: nb,threads,npairs,b,first,last,n,ns,q,start,k,i,j,p,tile
        logical :: invalid,need_basis

        ! Derivative order -1 produces the unmasked model on all original points.
        nb=1+(ng-1)/block_size
        tile=min(tile_size,block_size,ng)
        threads=min(workers,nb)
        npairs=ptr(nf+1)
        need_basis=.not.supplied .or. deriv>=1
        value=0
        status=0
        if (deriv>=1) grad(:nf)=0
        allocate(total_h(merge(npairs,0,deriv==2)),source=0.0_c_double)

        ! Workers hold only one point tile, a block of indices and the requested derivative sums.
        !$omp parallel num_threads(threads) default(shared) &
        !$omp private(b,first,last,ns,n,start,q,k,i,invalid,selected,xyz,trial,basis,g,h,v)
        allocate(selected(min(block_size,ng)),basis(tile,merge(nf,0,need_basis)))
        allocate(xyz(3,tile),trial(tile))
        allocate(g(merge(nf,0,deriv>=1)),h(size(total_h)))
        !$omp do ordered schedule(dynamic,1)
        do b=1,nb
            first=1+(b-1)*block_size
            last=first+min(block_size-1,ng-first)
            ns=0
            do q=first,last
                if (deriv>=0) then
                    if (.not.active(q)) cycle
                endif
                ns=ns+1
                selected(ns)=q
            enddo
            v=0
            g=0
            h=0
            invalid=.false.
            do start=1,ns,tile
                n=min(tile,ns-start+1)
                if (need_basis) then
                    do k=1,n
                        xyz(:,k)=points(:,selected(start+k-1))
                    enddo
                    call evaluate_basis(n,xyz,centers,ranges,orders,alpha,norm,basis)
                endif
                if (supplied) then
                    do k=1,n
                        trial(k)=model(selected(start+k-1))
                    enddo
                else
                    call form_model(n,coeff(:nf),basis,trial)
                endif
                if (deriv==-1) then
                    promol(selected(start:start+n-1))=trial(:n)
                    cycle
                endif
                if (.not.supplied .and. any(trial(:n)<=0 .or. .not.ieee_is_finite(trial(:n)))) then
                    invalid=.true.
                    exit
                endif
                call accumulate_tile(n,selected(start:start+n-1),basis,trial,rho(:ng),weights(:ng), &
                                     cutoff,amplitude_cutoff,positive,deriv,ptr,cols(:npairs),v,g,h)
            enddo

            ! Merge in original grid order so worker scheduling cannot change the answer.
            !$omp ordered
            if (invalid) status=1
            value=value+v
            if (deriv>=1) grad(:nf)=grad(:nf)+g
            if (deriv==2) total_h=total_h+h
            !$omp end ordered
        enddo
        !$omp end do
        deallocate(selected,basis,g,h,xyz,trial)
        !$omp end parallel

        ! Restore symmetric coefficient order, leaving screened pairs exactly zero.
        if (deriv/=2) return
        hessian(:int(nf,c_int64_t)*nf)=0
        do i=1,nf
            do p=ptr(i)+1,ptr(i+1)
                j=cols(p)+1
                hessian(int(i-1,c_int64_t)*nf+j)=total_h(p)
                hessian(int(j-1,c_int64_t)*nf+i)=total_h(p)
            enddo
        enddo
    end subroutine
end module
