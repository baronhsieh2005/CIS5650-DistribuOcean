import type { NetworkDrawState } from '../stage/networkStage';

export class NetworkDrawDiagnostics {
    private observations = 0;
    private publishedObservations = 0;
    private boundSum = 0;
    private lastBound: number | undefined;
    private minBound: number | undefined;
    private maxBound: number | undefined;
    private capacity: number | undefined;
    private lastSequence: number | undefined;
    private requestedInstances = 0;
    private presentationObservations = 0;
    private decodingSubmissions = 0;
    private boidSubmissionsDuringDecode = 0;
    private lastBank: number | null = null;
    private readonly clearOnly = { unpublished: 0, decoding: 0, empty: 0, failed: 0,
        disposed: 0, noViews: 0, unknown: 0 };

    observe(state: NetworkDrawState | undefined, drawnViews: number, viewCount: number): void {
        if (!Number.isInteger(viewCount) || viewCount < 0 || !Number.isInteger(drawnViews) ||
            drawnViews < 0 || drawnViews > viewCount) {
            throw new RangeError('Invalid draw view counts');
        }
        if (state) {
            if (!Number.isInteger(state.slotCapacity) || state.slotCapacity <= 0 ||
                !Number.isInteger(state.drawBound) || state.drawBound < 0 || state.drawBound > state.slotCapacity ||
                (state.completedSequence !== null && (!Number.isInteger(state.completedSequence) ||
                    state.completedSequence < 0 || state.completedSequence > 0xffffffff)) ||
                !['unpublished', 'decoding', 'empty', 'ready', 'failed', 'disposed'].includes(state.status) ||
                (state.completedSequence === null && (state.drawBound !== 0 || state.status === 'empty' || state.status === 'ready')) ||
                (state.status === 'unpublished' && state.completedSequence !== null) ||
                (state.status === 'empty' && state.drawBound !== 0) ||
                (state.status === 'ready' && state.drawBound === 0) ||
                (state.decodingSequence !== undefined && state.decodingSequence !== null &&
                    (!Number.isInteger(state.decodingSequence) || state.decodingSequence < 0 || state.decodingSequence > 0xffffffff)) ||
                (state.presentationBank !== undefined &&
                    (state.completedSequence === null ? state.presentationBank !== null :
                        state.presentationBank !== 0 && state.presentationBank !== 1)) ||
                (drawnViews > 0 && state.status !== 'ready')) {
                throw new RangeError('Invalid completed draw-bound observation');
            }
            ++this.observations;
            if (state.presentationBank !== undefined && state.decodingSequence !== undefined) {
                ++this.presentationObservations;
                this.lastBank = state.presentationBank;
                if (state.decodingSequence !== null) {
                    ++this.decodingSubmissions;
                    if (drawnViews > 0) ++this.boidSubmissionsDuringDecode;
                }
            }
            this.capacity = state.slotCapacity;
            if (state.completedSequence !== null) {
                ++this.publishedObservations;
                this.boundSum += state.drawBound;
                this.lastBound = state.drawBound;
                this.lastSequence = state.completedSequence;
                this.minBound = Math.min(this.minBound ?? state.drawBound, state.drawBound);
                this.maxBound = Math.max(this.maxBound ?? state.drawBound, state.drawBound);
                this.requestedInstances += state.drawBound * drawnViews;
            }
        }
        if (drawnViews !== 0) return;
        if (viewCount === 0) ++this.clearOnly.noViews;
        else if (state && state.status !== 'ready') ++this.clearOnly[state.status];
        else ++this.clearOnly.unknown;
    }

    report() {
        return { version: 1, variant: 'o3-slot-prefix-v1',
            boundMeaning: 'completed update slot prefix', observedSubmissions: this.observations,
            publishedSubmissions: this.publishedObservations, lastCompletedSequence: this.lastSequence ?? null,
            slotCapacity: this.capacity ?? null, lastCompletedBound: this.lastBound ?? null,
            minCompletedBound: this.minBound ?? null, maxCompletedBound: this.maxBound ?? null,
            meanCompletedBound: this.publishedObservations ? this.boundSum / this.publishedObservations : null,
            requestedInstances: this.requestedInstances, clearOnlyByReason: { ...this.clearOnly },
            presentation: { variant: 'o2-banked-presentation-v1', observedSubmissions: this.presentationObservations,
                submissionsDuringDecode: this.decodingSubmissions, boidSubmissionsDuringDecode: this.boidSubmissionsDuringDecode,
                lastBank: this.lastBank } };
    }
}
