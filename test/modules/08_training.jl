# Written by scripts/build_course.jl from course/08_training.jl: edit that file, not this one.

using Random: Xoshiro

function test_unit_cosine_schedule()
	println("🧪 Unit Test: The Cosine Schedule...")
	schedule = CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 100)
	@assert schedule(0) ≈ 0.1 && schedule(100) ≈ 0.01 && schedule(150) ≈ 0.01 "From max_lr to min_lr, and staying there"
	@assert schedule(50) ≈ 0.055 && isapprox(schedule(25), 0.0868; atol = 1.0e-4) "The middle, and a quarter"
	@assert all(schedule(t) > schedule(t + 1) for t in 0:99) "Falling at every epoch"
	println("  ✓ The values of the table")
	@assert try CosineSchedule(max_lr = 0.01, min_lr = 0.1); false catch error; error isa ArgumentError end
	println("  ✓ A minimum above the maximum refused")
	println("✅ The cosine schedule works correctly!")
end

test_unit_cosine_schedule()

function test_unit_clip_gradients()
	println("🧪 Unit Test: Gradient Clipping...")
	grads = (a = Float32[3, 4], layer = (b = Float32[6, 8], c = nothing))
	clipped, norm = clip_gradients(grads, 1.0)
	@assert norm ≈ sqrt(125) "The global norm through the tree"
	@assert sqrt(sum(abs2, clipped.a) + sum(abs2, clipped.layer.b)) ≈ 1 "Clipped to 1"
	@assert clipped.a ≈ grads.a ./ Float32(sqrt(125)) && clipped.layer.c === nothing "Every array by the same factor"
	@assert grads.a == Float32[3, 4] && eltype(clipped.a) == Float32 "The input unchanged; Float32 kept"
	println("  ✓ Clipped to the norm, the direction kept")
	small = (a = Float32[0.1, 0.2],)
	@assert first(clip_gradients(small, 1.0)) === small "A small gradient is returned as it is"
	_, huge = clip_gradients((a = Float32[1.0f20, 1.0f20],), 1.0)
	@assert isfinite(huge) "Squares summed in Float64: no overflow"
	println("  ✓ Small gradients left alone; no overflow")
	println("✅ Gradient clipping works correctly!")
end

test_unit_clip_gradients()

"""A trainer of the layer ŷ = [1 1] x + 0, with SGD(0.1) and the mean squared error, for the tests."""
line_trainer(; kwargs...) =
	Trainer(Linear(2 => 1), (weight = Float32[1 1], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss; kwargs...)

function test_unit_batch_and_step()
	println("🧪 Unit Test: A Batch and a Step...")
	x, y = Float32[1 0.5; 2 1], Float32[2 1]
	trainer = line_trainer()
	loss, grads = batch_gradients!(trainer, x, y)
	@assert loss ≈ 1.25 "Two samples times their mean loss, 0.625"
	@assert grads.weight ≈ Float32[2.5 5] && grads.bias ≈ Float32[3] "The gradients, summed over the samples"
	@assert trainer.ps.weight == Float32[1 1] "A batch moves nothing"
	println("  ✓ The sums of a batch")
	step!(trainer, grads, 2)
	@assert trainer.ps.weight ≈ Float32[0.875 0.75] && trainer.ps.bias ≈ Float32[-0.15] && trainer.step == 1 "w - 0.1 × the mean"
	println("  ✓ A step from their mean")
	clipped = line_trainer(clip_norm = 1)
	step!(clipped, grads, 2)
	moved = sqrt(sum(abs2, clipped.ps.weight .- Float32[1 1]) + sum(abs2, clipped.ps.bias))
	@assert moved ≈ 0.1 "Clipped to a norm of 1, the step is the learning rate long"
	println("  ✓ A clipped step")
	println("✅ A batch and a step work correctly!")
end

test_unit_batch_and_step()

function test_unit_train_epoch()
	println("🧪 Unit Test: An Epoch...")
	x, y = Float32[1 0.5; 2 1], Float32[2 1]
	trainer = line_trainer(schedule = CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 10))
	loss = train_epoch!(trainer, [(x[:, 1:1], y[:, 1:1]), (x[:, 2:2], y[:, 2:2])]; accumulation_steps = 2)
	@assert loss ≈ 0.625 && trainer.history.train_loss == [loss] "The mean loss over the samples, recorded"
	@assert trainer.epoch == 1 && trainer.step == 1 "One epoch, one step for its two batches"
	@assert trainer.history.learning_rates == [0.1] && trainer.optimiser_state.weight.rule.learning_rate == 0.1f0
	train_epoch!(trainer, [(x[:, 1:1], y[:, 1:1]), (x[:, 2:2], y[:, 2:2])])
	@assert trainer.step == 3 "A step for each batch without accumulation"
	@assert trainer.history.learning_rates[2] ≈ CosineSchedule(max_lr = 0.1, min_lr = 0.01, total_epochs = 10)(1)
	println("  ✓ Epochs, steps, history and schedule")
	tail = Trainer(Linear(1 => 1), (weight = Float32[1;;], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss)
	tail_loss = train_epoch!(tail, [(Float32[1;;], Float32[0;;])]; accumulation_steps = 4)
	@assert tail.ps.weight ≈ Float32[0.8;;] && tail_loss ≈ 1 && tail.step == 1 "A window of one sample divides by one"
	println("  ✓ A short last window")
	inputs, targets = randn(Xoshiro(1), Float32, 2, 8), randn(Xoshiro(2), Float32, 1, 8)
	large = line_trainer()
	train_epoch!(large, [(inputs, targets)])
	for (sizes, steps) in (([2, 2, 2, 2], 4), ([3, 3, 2], 3))
		ends = cumsum(sizes)
		batches = [(inputs[:, e - s + 1:e], targets[:, e - s + 1:e]) for (s, e) in zip(sizes, ends)]
		accumulated = line_trainer()
		train_epoch!(accumulated, batches; accumulation_steps = steps)
		@assert accumulated.step == 1 && accumulated.ps.weight ≈ large.ps.weight && accumulated.ps.bias ≈ large.ps.bias "Batches of $sizes, one step"
	end
	println("  ✓ Accumulated batches step as one large batch")
	println("✅ An epoch works correctly!")
end

test_unit_train_epoch()

function test_unit_evaluate()
	println("🧪 Unit Test: Evaluation...")
	classifier = Trainer(Linear(2 => 3), (weight = Float32[1 0; 0 1; 0 0], bias = zeros(Float32, 3)), NamedTuple(),
		SGD(0.1), cross_entropy_loss)
	loss, accuracy = evaluate(classifier, [(Float32[1 0; 0 1], [1, 3])])
	@assert accuracy == 0.5 && classifier.history.eval_loss == [loss] "Classes 1 and 2 against labels 1 and 3"
	@assert classifier.ps.weight == Float32[1 0; 0 1; 0 0] && classifier.step == 0 "Nothing moved"
	println("  ✓ Loss and accuracy")
	model = Sequential(Linear(4 => 8, relu), Dropout(0.5), Linear(8 => 1))
	ps, st = setup(Xoshiro(3), model)
	trainer = Trainer(model, ps, st, SGD(0.1), mse_loss)
	data = [(randn(Xoshiro(4), Float32, 4, 16), randn(Xoshiro(5), Float32, 1, 16))]
	first_loss, accuracy = evaluate(trainer, data)
	@assert evaluate(trainer, data)[1] == first_loss && accuracy === nothing "Dropout off: the same loss twice; no accuracy"
	@assert trainer.st === st "The trainer's state left alone"
	println("  ✓ Test mode, and no accuracy for a regression")
	println("✅ Evaluation works correctly!")
end

test_unit_evaluate()

function test_unit_checkpoint()
	println("🧪 Unit Test: Checkpoints...")
	folder = mktempdir()
	path = joinpath(folder, "runs", "line.jls")
	trainer = line_trainer()
	train_epoch!(trainer, [(Float32[1 0.5; 2 1], Float32[2 1])])
	weight = copy(trainer.ps.weight)
	@assert save_checkpoint(path, trainer) == path && isfile(path) && !isfile(path * ".tmp") "Written, and no temporary file"
	println("  ✓ Saved, in a new folder")
	trainer.ps.weight .= 0
	trainer.epoch, trainer.step = 999, 0
	empty!(trainer.history.train_loss)
	load_checkpoint!(trainer, path)
	@assert trainer.ps.weight == weight && trainer.epoch == 1 && trainer.step == 1 && length(trainer.history.train_loss) == 1
	println("  ✓ Restored")
	other = Trainer(Linear(3 => 1), (weight = Float32[1 1 1], bias = Float32[0]), NamedTuple(), SGD(0.1), mse_loss)
	@assert try load_checkpoint!(other, path); false catch error; error isa DimensionMismatch end "Another network refused"
	@assert other.ps.weight == Float32[1 1 1] "Nothing changed"
	println("  ✓ Another network's checkpoint refused")
	rm(folder; recursive = true)
	println("✅ Checkpoints work correctly!")
end

test_unit_checkpoint()

function test_module()
	println("🧪 RUNNING MODULE INTEGRATION TEST")
	println("Running unit tests...")
	test_unit_cosine_schedule()
	test_unit_clip_gradients()
	test_unit_batch_and_step()
	test_unit_train_epoch()
	test_unit_evaluate()
	test_unit_checkpoint()
	println("Running integration scenarios...")
	x = rand(Xoshiro(60), Float32, 2, 768) .* 4 .- 2
	labels = [sum(abs2, point) < 1.6 ? 1 : 2 for point in eachcol(x)]
	model = Sequential(Linear(2 => 32, relu), Dropout(0.1), Linear(32 => 2))
	schedule = CosineSchedule(max_lr = 0.02, min_lr = 0.001, total_epochs = 30)
	train = DataLoader(TensorDataset(x[:, 1:512], labels[1:512]); batch_size = 32, shuffle = true, rng = Xoshiro(61))
	test = DataLoader(TensorDataset(x[:, 513:end], labels[513:end]); batch_size = 128)
	ps, st = setup(Xoshiro(62), model)
	trainer = Trainer(model, ps, st, Adam(), cross_entropy_loss; schedule, clip_norm = 1.0)
	for _ in 1:30
		train_epoch!(trainer, train)
	end
	_, accuracy = evaluate(trainer, test)
	@assert accuracy > 0.9 "Held-out points classified: $accuracy"
	println("  ✓ A whole run: ", round(100accuracy; digits = 1), "% of held-out points right")
	in_order = DataLoader(TensorDataset(x[:, 1:512], labels[1:512]); batch_size = 32)
	ps, st = setup(Xoshiro(63), model)
	went_on = Trainer(model, ps, st, Adam(), cross_entropy_loss; schedule, clip_norm = 1.0)
	train_epoch!(went_on, in_order)
	train_epoch!(went_on, in_order)
	path = joinpath(mktempdir(), "run.jls")
	save_checkpoint(path, went_on)
	train_epoch!(went_on, in_order)
	ps, st = setup(Xoshiro(64), model)
	resumed = load_checkpoint!(Trainer(model, ps, st, Adam(), cross_entropy_loss), path)
	train_epoch!(resumed, in_order)
	@assert resumed.ps == went_on.ps && resumed.history == went_on.history && resumed.step == went_on.step "Bit for bit"
	println("  ✓ A run resumed from its checkpoint, bit for bit")
	rm(dirname(path); recursive = true)
	println("🎉 ALL TESTS PASSED! Module 08 is complete.")
end

test_module()
