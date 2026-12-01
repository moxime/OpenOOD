#!/bin/bash
#SBATCH --output=/mnt/beegfs/home/ossonce/tia-dl-ossonce/openood/jobs/job-%J.out
#SBATCH --error=/mnt/beegfs/home/ossonce/tia-dl-ossonce/openood/jobs/job-%J.err
#SBATCH --mail-user=mossonce@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --chdir=/mnt/beegfs/home/ossonce/tia-dl-ossonce/openood
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --constraint=v100


dataset=cifar10
method=ft_ortho

while :; do
    case $1 in
	-d )
	    shift
	    dataset=$1
	    ;;
	-n )
	    shift
	    network=$1
	    ;;
	-m )
	    shift
	    method=$1
	    ;;
	* )
	    break
	    ;;
    esac
    shift
done



echo $SLURM_JOB_ID is started
source ~/miniconda3/etc/profile.d/conda.sh

CONDA_ENV="openood"

conda activate $CONDA_ENV 

export CUDA_LAUNCH_BLOCKING=1

echo "started job by $(whoami)"

# nvidia-smi
# nvidia-smi -L

ulimit -n 4096
echo "setting ulimit -n to $(ulimit -n)"


seed=0

unset ckpt

# id / network: $1
case $dataset in

    cifar10)

	if [ -z $network ] ; then
	    network=resnet18_32x32
	fi

	case $network in

	    resnet20_32x32 )
		ckpt="checkpoints/cifar10_resnet20/best.ckpt"
		;;
	    resnet18_32x32 )
		ckpt_suffix=base_e100_lr0.1_default
		;;
	esac
	;;

    cifar100)
	network=resnet18_32x32
	ckpt_suffix=base_e100_lr0.1_default
	;;

    imagenet)
	network=resnet50
	ckpt="checkpoints/resnet50-0676ba61.pth"

	;;

    imagenet200)
	network=resnet18_224x224
	ckpt_suffix=base_e90_lr0.1_default
	;;

esac

echo $network $dataset

if [ -z $ckpt ] ; then
    ckpt=checkpoints/"$dataset"_"$network"_"$ckpt_suffix"/s"$seed"/best.ckpt
fi


ls -1 configs/datasets/$dataset/$dataset.yml \
   configs/networks/$network.yml \
   configs/datasets/$dataset/"$dataset"_tta_ood.yml \
   configs/preprocessors/base_preprocessor.yml \
   configs/postprocessors/$method.yml \
   configs/pipelines/test/test_tta_ood.yml \
   $ckpt > /dev/stdout

echo "[$dataset $network $method] $@" > /dev/stdout

git_branch=$(git rev-parse --abbrev-ref HEAD)

mkdir -p "results/$USER/$git_branch/"
      
echo job "$SLURM_JOB_ID [$dataset $network $method] $@" >> results/$USER/$git_branch/launched_jobs
      
python main.py --config configs/datasets/$dataset/$dataset.yml \
       configs/networks/$network.yml \
       configs/datasets/$dataset/"$dataset"_tta_ood.yml \
       configs/preprocessors/base_preprocessor.yml \
       configs/pipelines/test/test_tta_ood.yml \
       configs/postprocessors/$method.yml \
       --output_dir results/$USER/$git_branch \
       --network.checkpoint $ckpt \
       --seed $seed \
       --mark $SLURM_JOB_ID \
       --pipeline.ood_period 1. \
       --pipeline.ood_ratio 0.1 \
       "$@"

echo job "$SLURM_JOB_ID [$dataset $network $method] $@" >> results/$USER/$git_branch/finished_jobs

