! Blocked global LISA quadrature. All arrays are owned by the caller or by one OpenMP worker.
module lisa_grid_kernel
    use iso_c_binding
    use ieee_arithmetic, only: ieee_is_finite
    implicit none
    private
    integer, parameter :: partition_tile=512
    public :: lisa_grid, lisa_partition_weights, lisa_aim_moments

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

    function doubled_gaussian_sites(ranges,orders,alpha) result(doubled)
        integer, intent(in) :: ranges(:)
        real(c_double), intent(in) :: orders(:),alpha(:)
        logical :: doubled(size(ranges)-1)
        integer :: a,first,last

        ! Check each atom's Gaussian exponent sequence once, before distributing the grid.
        doubled=.false.
        do a=1,size(doubled)
            first=ranges(a)+1
            last=ranges(a+1)
            if (last<=first) cycle
            doubled(a)=all(orders(first:last)==2) .and. alpha(last)>0 .and. &
                       all(alpha(first:last-1)==2*alpha(first+1:last))
        enddo
    end function

    subroutine partition_tile_weights(n,xyz,centers,ranges,orders,alpha,norm,coeff,basis,fractions,doubled)
        integer, intent(in) :: n,ranges(:)
        real(c_double), intent(in) :: xyz(:,:),centers(:,:),orders(:),alpha(:),norm(:),coeff(:)
        real(c_double), intent(out) :: basis(:,:),fractions(:,:)
        logical, optional, intent(in) :: doubled(:)
        real(c_double) :: total
        integer :: a,k,first,last

        call evaluate_basis(n,xyz,centers,ranges,orders,alpha,norm,basis,doubled)
        do a=1,size(centers,2)
            first=ranges(a)+1
            last=ranges(a+1)
            call form_model(n,coeff(first:last),basis(:,first:last),fractions(a,:n))
        enddo

        ! Return zero rows for tails requiring the reference evaluator's rescaling.
        do k=1,n
            total=sum(fractions(:,k))
            if (total>tiny(total) .and. ieee_is_finite(total)) then
                fractions(:,k)=fractions(:,k)/total
            else
                fractions(:,k)=0
            endif
        enddo
    end subroutine

    subroutine lisa_partition_weights(ng,na,nf,points,centers,ranges,orders,alpha,norm,coeff,workers,fractions) bind(C)
        integer(c_int), value :: ng,na,nf,workers
        integer(c_int), intent(in) :: ranges(na+1)
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf),coeff(nf)
        real(c_double), intent(out) :: fractions(na,ng)
        integer, parameter :: tile=partition_tile
        real(c_double), allocatable :: basis(:,:)
        integer :: start,stop,n,threads

        ! Evaluate each tile with the same primitives and coefficients used by the optimizer.
        threads=min(workers,1+(ng-1)/tile)
        !$omp parallel num_threads(threads) default(shared) private(start,stop,n,basis)
        allocate(basis(min(tile,ng),nf))
        !$omp do schedule(static)
        do start=1,ng,tile
            stop=min(start+tile-1,ng)
            n=stop-start+1
            call partition_tile_weights(n,points(:,start:stop),centers,ranges,orders,alpha,norm,coeff,basis,fractions(:,start:stop))
        enddo
        !$omp end do
        deallocate(basis)
        !$omp end parallel
    end subroutine

    subroutine lisa_aim_moments(ng,na,nf,points,centers,ranges,orders,alpha,norm,coeff,workers, &
                                rho,weights,rank,nc,exponents,moments,tails) bind(C)
        integer(c_int), value :: ng,na,nf,workers,rank,nc
        integer(c_int), intent(in) :: ranges(na+1),exponents(3,nc)
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf),coeff(nf)
        real(c_double), intent(in) :: rho(ng),weights(ng)
        real(c_double), intent(out) :: moments(nc,na)
        logical(c_bool), intent(out) :: tails(ng)
        integer, parameter :: tile=partition_tile
        real(c_double), allocatable :: basis(:,:),fractions(:,:),powers(:,:,:),partial(:,:)
        real(c_double), parameter :: aim_density_cutoff=1.e-20_c_double
        real(c_double) :: xyz(3,tile),sample_density(tile),charge(tile),factor(tile),delta(tile),integral,radius
        integer :: indices(tile),start,i,k,n,axis,degree,a,c,threads

        logical :: doubled(na)

        ! Each worker keeps only the active samples and intermediate arrays for its tile.
        doubled=doubled_gaussian_sites(ranges,orders,alpha)
        moments=0
        tails=.false.
        threads=min(workers,1+(ng-1)/tile)
        !$omp parallel num_threads(threads) default(shared) &
        !$omp private(basis,fractions,powers,partial,xyz,sample_density,charge,factor,delta,radius,integral) &
        !$omp private(indices,start,i,k,n,axis,degree,a,c)
        allocate(basis(tile,nf),fractions(na,tile),powers(tile,0:rank,3),partial(nc,na))
        powers(:,0,:)=1
        !$omp do ordered schedule(static,1)
        do start=1,ng,tile
            n=0
            do i=start,start+min(tile-1,ng-start)
                if (weights(i)==0 .or. rho(i)==0) cycle
                n=n+1
                indices(n)=i
                xyz(:,n)=points(:,i)
                sample_density(n)=rho(i)
                charge(n)=-weights(i)*rho(i)
            enddo

            ! Exclude underflowed points here and return their indices for reference normalization.
            partial=0
            if (n>0) then
                call partition_tile_weights(n,xyz(:,:n),centers,ranges,orders,alpha,norm,coeff,basis,fractions(:,:n),doubled)
                do k=1,n
                    tails(indices(k))=all(fractions(:,k)==0)
                    if (tails(indices(k))) xyz(:,k)=0
                enddo
                do a=1,na
                    factor(:n)=charge(:n)*fractions(a,:n)

                    ! Screen a site's tile only if every active AIM density is below the cutoff.
                    do k=1,n
                        if (.not.(abs(sample_density(k)*fractions(a,k))<aim_density_cutoff)) exit
                    enddo
                    if (k>n) then
                        ! Bound all Cartesian components, including high powers at distant points.
                        radius=1
                        do axis=1,3
                            radius=max(radius,maxval(abs(xyz(axis,:n)-centers(axis,a))))
                        enddo
                        if (sum(abs(factor(:n)))*radius**rank <= epsilon(1._c_double)*n/ng) cycle
                    endif

                    do axis=1,3
                        delta(:n)=xyz(axis,:n)-centers(axis,a)
                        do degree=1,rank
                            powers(:n,degree,axis)=powers(:n,degree-1,axis)*delta(:n)
                        enddo
                    enddo

                    ! QCP supplies the component order. Reuse each axis power across components.
                    do c=1,nc
                        integral=0
                        !$omp simd reduction(+:integral)
                        do k=1,n
                            integral=integral+factor(k)*powers(k,exponents(1,c),1)* &
                                     powers(k,exponents(2,c),2)*powers(k,exponents(3,c),3)
                        enddo
                        partial(c,a)=integral
                    enddo
                enddo
            endif

            ! Merge in grid order so varying the number of threads preserves the result.
            !$omp ordered
            moments=moments+partial
            !$omp end ordered
        enddo
        !$omp end do
        deallocate(basis,fractions,powers,partial)
        !$omp end parallel
    end subroutine

    subroutine lisa_sc_update_checked(ng,na,nf,points,centers,ranges,orders,alpha,norm,rho,weights,coeff, &
                                      cutoff,block_size,tile_size,workers,promol,updated,omitted) bind(C)
        integer(c_int), value :: ng,na,nf,block_size,tile_size,workers
        real(c_double), value :: cutoff
        integer(c_int), intent(in) :: ranges(na+1)
        real(c_double), intent(in) :: points(3,ng),centers(3,na),orders(nf),alpha(nf),norm(nf)
        real(c_double), intent(in) :: rho(ng),weights(ng),coeff(nf)
        real(c_double), intent(out) :: promol(ng),updated(nf)
        integer(c_int), intent(out) :: omitted
        real(c_double), allocatable :: basis(:,:),factor(:),partial(:)
        integer :: nb,tile,threads,b,first,last,start,stop,n,k,i,q
        logical :: doubled(na),invalid

        doubled=doubled_gaussian_sites(ranges,orders,alpha)

        ! Each worker holds one basis tile while producing its block's shell populations.
        nb=1+(ng-1)/block_size
        tile=min(tile_size,block_size,ng)
        threads=min(workers,nb)
        updated=0
        omitted=0
        invalid=.false.
        !$omp parallel num_threads(threads) default(shared) reduction(+:omitted) reduction(.or.:invalid) &
        !$omp private(b,first,last,start,stop,n,k,i,q,basis,factor,partial)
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

                ! Count lost target points during the existing cutoff pass.
                if (all(rho(start:stop)<cutoff)) cycle
                do k=1,n
                    q=start+k-1
                    factor(k)=0
                    if (rho(q)<cutoff) cycle
                    if (.not.ieee_is_finite(promol(q))) then
                        invalid=.true.
                    else if (promol(q)<cutoff .or. promol(q)<=0) then
                        omitted=omitted+1
                    else
                        factor(k)=weights(q)*(rho(q)/promol(q))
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
        if (invalid) omitted=-1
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
                ! Supplied Newton models can be masked only for the ordinary cutoff objective.
                if (any(.not.ieee_is_finite(trial(:n))) .or. &
                    ((positive .or. .not.supplied) .and. any(trial(:n)<=0))) then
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

        ! Finite trials can still overflow when forming or summing their derivatives.
        if (.not.ieee_is_finite(value)) status=1
        if (deriv>=1) then
            if (any(.not.ieee_is_finite(grad(:nf)))) status=1
        endif
        if (deriv/=2) return
        if (any(.not.ieee_is_finite(total_h))) status=1
        if (status/=0) return

        ! Restore symmetric coefficient order, leaving screened pairs exactly zero.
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
