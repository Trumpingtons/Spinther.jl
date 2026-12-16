# Written by scripts/build_course.jl from course/05_dataloader.jl: edit that file, not this one.

using Random: Xoshiro

"""A dataset of `size` samples, each the string "item_i": the interface, and nothing else."""
struct ItemDataset <: Dataset
	size::Int
end

Base.length(dataset::ItemDataset) = dataset.size
Base.getindex(dataset::ItemDataset, i::Integer) = "item_$(i)"

"""A dataset that forgets its length."""
struct ForgetfulDataset <: Dataset end

function test_unit_dataset()
	println("🧪 Unit Test: The Dataset Interface...")
	dataset = ItemDataset(10)
	@assert length(dataset) == 10 && dataset[1] == "item_1" && dataset[10] == "item_10"
	@assert dataset[end] == "item_10" "dataset[end] is the last sample"
	@assert (firstindex(dataset), lastindex(dataset)) == (1, 10)
	forgot = try
		length(ForgetfulDataset())
		false
	catch error
		error isa MethodError
	end
	@assert forgot "A dataset with no length method has no length"
	println("✅ The Dataset interface works correctly!")
end

test_unit_dataset()

function test_unit_tensordataset()
	println("🧪 Unit Test: TensorDataset...")
	features = Float32[1 3 5; 2 4 6]   # 3 samples of 2 features, one column each
	labels = [1, 2, 1]
	dataset = TensorDataset(features, labels)
	@assert length(dataset) == 3
	x, y = dataset[2]
	@assert x == Float32[3, 4] && y == 2
	@assert dataset[end] == (Float32[5, 6], 1)
	@assert x isa SubArray && parent(x) === features "A sample is a view of the array, not a copy"
	images = rand(Xoshiro(1), Float32, 4, 4, 3, 5)
	@assert size(TensorDataset(images)[5][1]) == (4, 4, 3) && TensorDataset(images)[5][1] == images[:, :, :, 5]
	refused(f, kind) = try
		f()
		false
	catch error
		error isa kind
	end
	@assert refused(() -> dataset[10], BoundsError) && refused(() -> dataset[0], BoundsError)
	@assert refused(() -> TensorDataset(Float32[1 3; 2 4], [1, 2, 1]), DimensionMismatch)
	@assert refused(() -> TensorDataset(), ArgumentError)
	println("✅ TensorDataset works correctly!")
end

test_unit_tensordataset()

function test_unit_dataloader()
	println("🧪 Unit Test: DataLoader...")
	features = Float32[1 3 5 7 9; 2 4 6 8 10]   # 5 samples
	labels = [1, 2, 1, 2, 1]
	dataset = TensorDataset(features, labels)
	loader = DataLoader(dataset; batch_size = 2)
	@assert length(loader) == 3 "cld(5, 2) = 3"
	batches = collect(loader)
	@assert length(batches) == 3
	@assert size(batches[1][1]) == (2, 2) && size(batches[1][2]) == (2,)
	@assert size(batches[3][1]) == (2, 1) && size(batches[3][2]) == (1,) "The last batch is smaller"
	@assert batches[1] == (Float32[1 3; 2 4], [1, 2]) "In order, the first batch is samples 1 and 2"
	@assert eltype(batches[1][1]) == Float32 && eltype(batches[1][2]) == Int
	shuffled = only(collect(DataLoader(dataset; batch_size = 5, shuffle = true, rng = Xoshiro(1))))
	@assert sort(collect(eachcol(shuffled[1]))) == collect(eachcol(features)) "A shuffled epoch has every sample once"
	@assert collate([]) == ()
	refused(batch_size) = try
		DataLoader(dataset; batch_size)
		false
	catch error
		error isa ArgumentError || error isa TypeError
	end
	@assert all(refused, (0, -1, true, 1.5)) "A batch size is a positive integer"
	println("✅ DataLoader works correctly!")
end

test_unit_dataloader()

function test_unit_dataloader_deterministic()
	println("🧪 Unit Test: Reproducible Shuffling...")
	dataset = TensorDataset(Float32.(reshape(1:16, 2, 8)), collect(1:8))
	epoch(loader) = reduce(vcat, [y for (x, y) in loader])   # the order of the samples in an epoch
	@assert epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) ==
		epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) "The same seed gives the same batches"
	@assert epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(42))) !=
		epoch(DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(123)))
	loader = DataLoader(dataset; batch_size = 2, shuffle = true, rng = Xoshiro(7))
	first_epoch, second_epoch = epoch(loader), epoch(loader)
	@assert first_epoch != second_epoch "Each epoch takes a new order"
	@assert sort(first_epoch) == sort(second_epoch) == 1:8
	println("✅ Reproducible shuffling works correctly!")
end

test_unit_dataloader_deterministic()

function test_unit_pad_image()
	println("🧪 Unit Test: Padding...")
	grey = pad_image(ones(Float32, 8, 8), 4)
	@assert size(grey) == (16, 16) && grey[1, 1] == 0 && grey[5, 5] == 1 && grey[12, 12] == 1 && grey[13, 13] == 0
	@assert sum(grey) == 64 "The image is copied once, into the middle"
	colour = rand(Xoshiro(2), Float32, 8, 8, 3)
	padded = pad_image(colour, 4)
	@assert size(padded) == (16, 16, 3) && padded[5:12, 5:12, :] == colour
	@assert pad_image(colour, 0) == colour
	refused = try
		pad_image(ones(Float32, 10), 4)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused "A vector is not an image"
	println("✅ Padding works correctly!")
end

test_unit_pad_image()

function test_unit_random_crop_region()
	println("🧪 Unit Test: Where to Crop...")
	rng = Xoshiro(3)
	corners = [random_crop_region(rng, 40, 40, 32, 32) for _ in 1:500]
	@assert all(((top, left),) -> 1 <= top <= 9 && 1 <= left <= 9, corners)
	@assert extrema(first.(corners)) == (1, 9) && extrema(last.(corners)) == (1, 9) "Both ends must be reached"
	@assert random_crop_region(rng, 32, 32, 32, 32) == (1, 1)
	@assert all(random_crop_region(rng, 30, 40, 28, 32)[1] <= 3 for _ in 1:100)
	println("✅ Choosing where to crop works correctly!")
end

test_unit_random_crop_region()

function test_unit_augmentation()
	println("🧪 Unit Test: Augmentation...")
	image = [1 2 3; 4 5 6]
	@assert RandomHorizontalFlip(1.0)(image) == [3 2 1; 6 5 4]
	@assert RandomHorizontalFlip(0.0)(image) === image "p = 0 never flips"
	colour = rand(Xoshiro(4), Float32, 32, 32, 3)
	@assert RandomHorizontalFlip(1.0)(colour) == colour[:, end:-1:1, :] "The width is the second dimension"
	@assert size(RandomCrop(32; padding = 4, rng = Xoshiro(5))(colour)) == (32, 32, 3)
	@assert size(RandomCrop(28; rng = Xoshiro(6))(rand(Xoshiro(7), Float32, 28, 28))) == (28, 28)
	@assert size(RandomCrop((20, 24); padding = 2, rng = Xoshiro(8))(colour)) == (20, 24, 3)
	@assert RandomCrop(32; padding = 0)(colour) == colour "With no padding, a crop of the full size is the image"
	shifted = RandomCrop(8; padding = 1, rng = Xoshiro(9))(ones(Float32, 8, 8))
	@assert count(iszero, shifted) in (0, 8, 15) "A crop of a padded image: zeros on one or two sides, or none"
	augment = RandomCrop(32; rng = Xoshiro(10)) ∘ RandomHorizontalFlip(0.5; rng = Xoshiro(11))
	@assert size(augment(colour)) == (32, 32, 3)
	flip = RandomHorizontalFlip(0.5; rng = Xoshiro(12))
	flips = count(_ -> flip([1 2]) == [2 1], 1:100)
	@assert 20 < flips < 80 "With p = 0.5, about half: $(flips) flips in 100"
	refused = try
		RandomHorizontalFlip(1.5)
		false
	catch error
		error isa ArgumentError
	end
	@assert refused
	println("✅ Augmentation works correctly!")
end

test_unit_augmentation()

function test_unit_training_integration()
	println("🧪 Unit Test: A Training Workflow...")
	features = randn(Xoshiro(13), Float32, 20, 1000)   # 1,000 samples of 20 features
	labels = rand(Xoshiro(14), 1:5, 1000)
	train = TensorDataset(features[:, 1:800], labels[1:800])
	valid = TensorDataset(features[:, 801:end], labels[801:end])
	train_loader = DataLoader(train; batch_size = 32, shuffle = true, rng = Xoshiro(15))
	valid_loader = DataLoader(valid; batch_size = 32)
	@assert (length(train), length(train_loader), length(valid), length(valid_loader)) == (800, 25, 200, 7)
	model = Sequential(Linear(20 => 16, relu), Linear(16 => 5))
	ps, st = setup(Xoshiro(16), model)
	st = testmode(st)
	seen = Int[]
	for (x, y) in train_loader
		@assert size(x, 1) == 20 && size(x, 2) == length(y) <= 32
		logits, _ = model(x, ps, st)
		@assert size(logits) == (5, length(y)) && isfinite(cross_entropy_loss(logits, y))
		append!(seen, y)
	end
	@assert length(seen) == 800 && sort(seen) == sort(labels[1:800]) "An epoch serves every sample once"
	@assert sum(length(y) for (_, y) in valid_loader) == 200
	println("✅ A training workflow works correctly!")
end

test_unit_training_integration()

"""Images `(H, W, C, N)` and their classes, each image transformed by `transform` each time it is served."""
struct AugmentedDataset{T, F} <: Dataset
	images::T
	labels::Vector{Int}
	transform::F
end

Base.length(dataset::AugmentedDataset) = length(dataset.labels)
Base.getindex(dataset::AugmentedDataset, i::Integer) = (dataset.transform(getobs(dataset.images, i)), dataset.labels[i])

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_dataset()
	test_unit_tensordataset()
	test_unit_dataloader()
	test_unit_dataloader_deterministic()
	test_unit_pad_image()
	test_unit_random_crop_region()
	test_unit_augmentation()
	println("Running integration scenarios...")
	test_unit_training_integration()
	augment = RandomCrop(8; padding = 2, rng = Xoshiro(26)) ∘ RandomHorizontalFlip(0.5; rng = Xoshiro(27))
	images = randn(Xoshiro(28), Float32, 8, 8, 3, 100)
	dataset = AugmentedDataset(images, rand(Xoshiro(29), 1:10, 100), augment)
	loader = DataLoader(dataset; batch_size = 16, shuffle = true, rng = Xoshiro(30))
	batches = collect(loader)
	@assert length(batches) == 7 && all(size(x)[1:3] == (8, 8, 3) for (x, _) in batches)
	@assert sum(size(x, 4) for (x, _) in batches) == 100
	@assert length(unique(dataset[1][1] for _ in 1:10)) > 1 "Each time a sample is served, it is augmented anew"
	println("🎉 ALL TESTS PASSED! Module 05 is complete.")
end

test_module()
